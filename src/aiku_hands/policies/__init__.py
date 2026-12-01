"""Policy variants built on lerobot 0.7.0 policies (loaded as lerobot plugins).

Each sub-package registers its config with ``@PreTrainedConfig.register_subclass`` on import, so it is
selected with ``--policy.discover_packages_path=aiku_hands.policies.<name> --policy.type=<name>``.
"""
