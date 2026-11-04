"""
Who is asking. In production these fields come from the Entra ID login token.
In the demo, the UI lets you pick a user from the `users` table.

IMPORTANT: tools take a `User` object created here -- never a store id chosen by the LLM.
"""
from dataclasses import dataclass

import duckdb

from .config import DB_PATH

STORE_MANAGER = "store_manager"
REGIONAL_MANAGER = "regional_manager"


@dataclass(frozen=True)
class User:
    user_id: str
    display_name: str
    role: str
    region: str
    store_id: int | None = None  # set for store managers only

    @property
    def is_regional(self) -> bool:
        return self.role == REGIONAL_MANAGER

    @property
    def can_see_cost(self) -> bool:
        return self.is_regional

    @property
    def policy_audiences(self) -> list[str]:
        return ["all", "regional"] if self.is_regional else ["all"]


def get_user(user_id: str) -> User:
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        row = con.execute(
            "SELECT user_id, display_name, role, region, store_id FROM users WHERE user_id = ?",
            [user_id],
        ).fetchone()
    if row is None:
        raise ValueError(f"Unknown user: {user_id}")
    return User(*row)


def list_users() -> list[User]:
    with duckdb.connect(str(DB_PATH), read_only=True) as con:
        rows = con.execute(
            "SELECT user_id, display_name, role, region, store_id FROM users ORDER BY role DESC, user_id"
        ).fetchall()
    return [User(*r) for r in rows]
