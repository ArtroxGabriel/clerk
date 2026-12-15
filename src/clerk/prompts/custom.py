from __future__ import annotations

from typing import TYPE_CHECKING

from .base import inject_meeting_context

if TYPE_CHECKING:
    from .base import PromptStrategy


class CustomPromptStrategy:
    """Strategy supporting user-defined custom prompt templates for summary and consolidation stages."""

    def __init__(
        self,
        summary_template: str | None = None,
        consolidation_template: str | None = None,
        fallback_strategy: PromptStrategy | None = None,
    ) -> None:
        self.summary_template = summary_template
        self.consolidation_template = consolidation_template
        self.fallback_strategy = fallback_strategy

    def build_summary_prompt(
        self, transcript: str, language: str, is_video: bool, meeting_context: str | None = None
    ) -> str:
        if not self.summary_template:
            if self.fallback_strategy:
                return self.fallback_strategy.build_summary_prompt(
                    transcript=transcript,
                    language=language,
                    is_video=is_video,
                    meeting_context=meeting_context,
                )
            raise ValueError("No summary template or fallback strategy provided.")

        template = self.summary_template
        if "{transcript}" in template:
            prompt = template.replace("{transcript}", transcript)
            prompt = prompt.replace("{language}", language)
            return inject_meeting_context(prompt, meeting_context)

        # If user template omits {transcript} placeholder, append transcript with security delimiters
        formatted = template.replace("{language}", language)
        rendered = (
            f"{formatted}\n\nTranscript:\n<<<TRANSCRIPT>>>\n{transcript}\n<<<END TRANSCRIPT>>>"
        )
        return inject_meeting_context(rendered, meeting_context)

    def build_consolidation_prompt(
        self, category: str, items: str, language: str, meeting_context: str | None = None
    ) -> str:
        if not self.consolidation_template:
            if self.fallback_strategy:
                return self.fallback_strategy.build_consolidation_prompt(
                    category=category,
                    items=items,
                    language=language,
                    meeting_context=meeting_context,
                )
            raise ValueError("No consolidation template or fallback strategy provided.")

        template = self.consolidation_template
        if "{items}" in template:
            prompt = template.replace("{items}", items)
            prompt = prompt.replace("{category}", category)
            prompt = prompt.replace("{language}", language)
            return inject_meeting_context(prompt, meeting_context)

        formatted = template.replace("{category}", category).replace("{language}", language)
        rendered = f"{formatted}\n\nItems to consolidate:\n<<<ITEMS>>>\n{items}\n<<<END ITEMS>>>"
        return inject_meeting_context(rendered, meeting_context)

    def build_review_prompt(self, draft: str, language: str) -> str:
        if self.fallback_strategy:
            return self.fallback_strategy.build_review_prompt(draft=draft, language=language)
        raise ValueError("No fallback strategy provided for review prompt.")
