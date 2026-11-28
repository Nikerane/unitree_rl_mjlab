# Historical protocol unit fixtures

These files remove test dependence on unmounted external experiment archives.

- thirty_producer_manifest.json: genuine Vega producer manifest from /cephhome/eunikhilr/campaigns/z1-training-thirty-20261030-v2/manifest.json, recovered read-only2026-11-21; production validate_producer confirms canonical SHA77a3e31704964e681c775d2e5c37c9ea4c15ca8d3291f639ce8cf56a478be9b1 and inventory closure.
- timing_noise_base_metadata020.json: metadata field extracted without semantic edits from that authenticated manifest.
- pre_depth031_impact_speed_contract.py: genuine frozen Oct30 producer source, SHA1012bdb3b4cf1c129af87faa55e05c4e3b2094d34ddc32154c48a5e24bc83296, pinned by its manifest source inventory and asserted by test_depth_reward031.py. This replaces dependence on the unavailable Nov1 local pre031 archive with an authenticated earlier source. Its full legacy-metadata byte-equivalence check passes; current code was not substituted as historical evidence.

No fixture authorizes execution, training, or treating historical results as current configuration.
