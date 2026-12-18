#
# Copyright (c) 2024-2026, Daily
#
# SPDX-License-Identifier: BSD 2-Clause License
#

"""Inshurik fork patches 1 and 4 on LLMAssistantAggregator.

Patch 1: a final function-call result whose entry another task already removed from
``_function_calls_in_progress`` is absorbed, not raised as ``KeyError`` (prod ErrorFrame
"Error processing frame: 'call_<id>'", ~5/day before the fix).

Patch 4: tokens from an LLM response that started before an interruption are dropped
once ``reset()`` has bumped the aggregation generation, so they never interleave into
the next reply (inshurik run 1274). A line spoken with a ``TTSSpeakFrame`` has no
``LLMFullResponseStartFrame``, so its turn takes the current generation when its
``TTSStartedFrame`` opens it, except straight after an interruption, when that frame may
belong to a stream that is still draining.
"""

import unittest

from pipecat.frames.frames import (
    FunctionCallInProgressFrame,
    FunctionCallResultFrame,
    InterruptionFrame,
    LLMAssistantPushAggregationFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TTSStartedFrame,
    TTSTextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import LLMAssistantAggregator
from pipecat.tests.utils import SleepFrame, run_test
from pipecat.utils.text.base_text_aggregator import TextType


class TestFinishedResultRace(unittest.IsolatedAsyncioTestCase):
    async def test_result_for_a_call_already_removed_is_absorbed(self):
        aggregator = LLMAssistantAggregator(LLMContext())
        in_progress = FunctionCallInProgressFrame(
            function_name="f", tool_call_id="call_1", arguments={}
        )
        result = FunctionCallResultFrame(
            function_name="f", tool_call_id="call_1", arguments={}, result={"ok": True}
        )
        # A concurrent handler removed the entry between the caller's membership check
        # and the removal inside _handle_function_call_finished.
        self.assertNotIn("call_1", aggregator._function_calls_in_progress)
        await aggregator._handle_function_call_finished(result, in_progress)
        self.assertNotIn("call_1", aggregator._function_calls_in_progress)


class TestStaleTokensAfterInterruption(unittest.IsolatedAsyncioTestCase):
    async def test_tokens_from_the_interrupted_response_never_reach_the_next_reply(self):
        context = LLMContext()
        aggregator = LLMAssistantAggregator(context)
        await run_test(
            aggregator,
            frames_to_send=[
                LLMFullResponseStartFrame(),
                LLMTextFrame("Hello "),
                SleepFrame(),
                InterruptionFrame(),
                # 1.17 closes an interrupted turn behind the text frames already
                # queued (the user heard those). Let that close run first: the
                # frames below arrive after it.
                SleepFrame(),
                # Still draining from the interrupted response: no new start frame yet.
                LLMTextFrame("stale "),
                LLMTextFrame("words "),
                SleepFrame(),
                LLMFullResponseStartFrame(),
                LLMTextFrame("Fresh "),
                LLMTextFrame("reply."),
                LLMFullResponseEndFrame(),
            ],
        )
        contents = [m["content"] for m in context.messages]
        self.assertEqual(contents[-1], "Fresh reply.")
        self.assertFalse(any("stale" in c for c in contents), contents)

    async def test_reset_moves_the_generation_on(self):
        aggregator = LLMAssistantAggregator(LLMContext())
        before = aggregator._aggregation_generation
        await aggregator.reset()
        self.assertEqual(aggregator._aggregation_generation, before + 1)


class TestSpokenLineGeneration(unittest.IsolatedAsyncioTestCase):
    async def _assistant_lines(self, frames) -> list[str]:
        context = LLMContext()
        await run_test(LLMAssistantAggregator(context), frames_to_send=frames)
        return [m["content"] for m in context.messages if m.get("role") == "assistant"]

    async def test_a_spoken_line_after_an_llm_reply_reaches_the_context(self):
        # The reply's own reset() moved the generation on, and the TTSSpeakFrame line
        # that follows has no LLMFullResponseStartFrame to take the new one.
        lines = await self._assistant_lines(
            [
                LLMFullResponseStartFrame(),
                LLMTextFrame("Let me look that up."),
                LLMFullResponseEndFrame(),
                TTSStartedFrame(append_to_context=True),
                TTSTextFrame("One moment please.", text_type=TextType.SENTENCE),
                LLMAssistantPushAggregationFrame(),
            ]
        )
        self.assertEqual(lines, ["Let me look that up.", "One moment please."])

    async def test_a_tts_start_straight_after_an_interruption_takes_no_stale_text(self):
        lines = await self._assistant_lines(
            [
                LLMFullResponseStartFrame(),
                LLMTextFrame("Your premium would be "),
                SleepFrame(),
                InterruptionFrame(),
                SleepFrame(),
                # The interrupted reply's audio and words, still on their way.
                TTSStartedFrame(append_to_context=True),
                LLMTextFrame("forty dollars a month."),
                LLMAssistantPushAggregationFrame(),
            ]
        )
        self.assertEqual(lines, ["Your premium would be"])

    async def test_a_tts_start_after_an_interruption_with_no_open_turn_takes_no_stale_text(self):
        # 1.17 resets at once for an interruption that finds no assistant turn open
        # (here the reply's own end frame closed it). As on 1.16, a TTSStartedFrame
        # straight after it may belong to audio still draining, so it takes no
        # generation and that audio's words stay out of the context.
        lines = await self._assistant_lines(
            [
                LLMFullResponseStartFrame(),
                LLMTextFrame("Let me look that up."),
                LLMFullResponseEndFrame(),
                SleepFrame(),
                InterruptionFrame(),
                SleepFrame(),
                TTSStartedFrame(append_to_context=True),
                LLMTextFrame("stale words."),
                LLMAssistantPushAggregationFrame(),
            ]
        )
        self.assertEqual(lines, ["Let me look that up."])


if __name__ == "__main__":
    unittest.main()
