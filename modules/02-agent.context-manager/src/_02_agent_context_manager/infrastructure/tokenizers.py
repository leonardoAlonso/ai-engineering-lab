from _02_agent_context_manager.domain.models import ModelCapabilities


class WordTokenCounter:
    """Artificial rule can no be used as real tokenizer for production
    Count by word or separated fragments by wite spaces
    """

    def count(self, text: str, model: ModelCapabilities) -> int:
        splited_text = text.split()
        return len(splited_text)


class CharacterTokenCounter:
    """Artificial rule can not be used a real tokenizer for production
    Counts every unicode character
    """

    def count(self, text: str, model: ModelCapabilities) -> int:
        return len(text)
