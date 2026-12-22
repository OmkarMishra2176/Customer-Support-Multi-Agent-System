from pydantic_settings import BaseSettings , SettingsConfigDict

class Settings(BaseSettings):
    database_url: str = ""

    pinecone_api_key: str = ""
    pinecone_index: str = "enterprise-agent"
    pinecone_cloud: str = "aws"
    pinecone_region: str = "us-east-1"

    embedding_model: str = "openai/text-embedding-3-small"

    openrouter_api_key: str = ""
    chat_model: str = "recursive/flint-v1.0:free"
    
    rius_api_key: str = ""
    rius_service_name: str = "Enterprise-Agent"
    rius_capture_content: bool = False

    nemoguardrails_llm_framework: str = "langchain"
    enable_nemo: bool = True

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False
    )


settings = Settings()
