from dataclasses import dataclass, field


@dataclass
class RawPost:
    text: str
    source: str
    timestamp: str
    post_type: str
    metadata: dict = field(default_factory=dict)
