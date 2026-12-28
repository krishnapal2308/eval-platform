import os

# Matches the Postgres service in docker-compose.yml.
LOCAL_DATABASE_URL = "postgresql+asyncpg://eval:eval@localhost:5432/eval"


def database_url() -> str:
    return os.environ.get("DATABASE_URL", LOCAL_DATABASE_URL)
