"""Token-only fixture for controller tests with no loaded model."""


class TokenFixture:
    @staticmethod
    def repair_bytes(ids):
        return b"x" * len(ids)
