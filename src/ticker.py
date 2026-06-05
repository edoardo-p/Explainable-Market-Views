from dataclasses import dataclass


@dataclass(frozen=True)
class Ticker:
    _id: int
    name: str
    asset_class: str
    geography: str
    micro_asset_class: str
    micro_geography: str

    def is_quality_match(self, quality_name: str, quality_value: str) -> bool:
        return getattr(self, quality_name, None) == quality_value
