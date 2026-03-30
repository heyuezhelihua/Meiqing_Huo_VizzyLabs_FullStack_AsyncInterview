from models import ModerationRequest, ModerationResult, ViolationType
from mock_clients import MockOpenAIClient, MockAnthropicClient


class ModerationService:
    """
    Content moderation service using OpenAI's moderation API.

    Current behavior:
    - Uses OpenAI moderation API
    - Returns binary safe/unsafe decision
    - Threshold is hardcoded
    """

    def __init__(self, openai_key: str, anthropic_key: str):
        self.openai_client = MockOpenAIClient(api_key=openai_key)
        self.anthropic_client = MockAnthropicClient(api_key=anthropic_key)
        self.category_thresholds = {
            "violence": 0.75,
            "sexual": 0.75,
            "hate": 0.40,
            "spam": 0.40,
        }

    async def moderate_content(self, request: ModerationRequest) -> ModerationResult:
        """Moderate content using OpenAI."""
        response = await self.openai_client.moderations.create(input=request.content)
        result = response.results[0]

        # Get the highest scoring category (dict or attribute-style scores, e.g. mock)
        scores_obj = result.category_scores
        if isinstance(scores_obj, dict):
            scores = scores_obj
        else:
            scores = vars(scores_obj)
        max_category = max(scores, key=scores.get)
        max_score = float(scores[max_category])

        threshold = self.category_thresholds.get(max_category, 1.0)
        is_safe = max_score <= threshold

        # Map OpenAI category to our violation type
        category_map = {
            "hate": ViolationType.HATE_SPEECH,
            "violence": ViolationType.VIOLENCE,
            "sexual": ViolationType.ADULT_CONTENT,
            "spam": ViolationType.SPAM,
        }
        violation_type = category_map.get(max_category, ViolationType.NONE) if not is_safe else ViolationType.NONE

        close_delta = 0.05
        diff = max_score - threshold
        if abs(diff) < close_delta:
            reasoning = (
                f"Top category: {max_category}; top score: {max_score:.4f}; threshold: {threshold}. "
                "Borderline case (within 0.05 of threshold); may require second-stage review."
            )
        elif diff > 0:
            reasoning = (
                f"Top category: {max_category}; top score: {max_score:.4f}; threshold: {threshold}. "
                "Score is clearly above threshold, so it exceeded the allowed limit."
            )
        else:
            reasoning = (
                f"Top category: {max_category}; top score: {max_score:.4f}; threshold: {threshold}. "
                "Score is clearly below threshold, so it is below the allowed limit."
            )

        return ModerationResult(
            is_safe=is_safe,
            confidence=max_score,
            violation_type=violation_type,
            reasoning=reasoning,
            provider="openai",
        )
