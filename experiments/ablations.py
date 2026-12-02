"""CABAL ablations for the OSM -> DHI -> GRC pipeline."""

from dataclasses import dataclass


@dataclass(frozen=True)
class AblationConfig:
    dhi_only: bool = False
    dhi_without_quota: bool = False
    grc_without_relations: bool = False
    grc_edge_shuffle: bool = False
    grc_without_dhi: bool = False

    @property
    def label(self):
        for enabled, name in (
            (self.dhi_only, "dhi_only"),
            (self.dhi_without_quota, "dhi_without_quota"),
            (self.grc_without_relations, "grc_without_relations"),
            (self.grc_edge_shuffle, "grc_edge_shuffle"),
            (self.grc_without_dhi, "grc_without_dhi"),
        ):
            if enabled:
                return name
        return "full"

    def __post_init__(self):
        if sum((self.dhi_only, self.dhi_without_quota,
                self.grc_without_relations, self.grc_edge_shuffle,
                self.grc_without_dhi)) > 1:
            raise ValueError("一次只能启用一个消融因素")

    @staticmethod
    def main_suite():
        return [
            ("dhi_only", AblationConfig(dhi_only=True)),
            ("dhi_without_quota", AblationConfig(dhi_without_quota=True)),
            ("grc_without_relations",
             AblationConfig(grc_without_relations=True)),
            ("grc_edge_shuffle", AblationConfig(grc_edge_shuffle=True)),
            ("grc_without_dhi", AblationConfig(grc_without_dhi=True)),
        ]
