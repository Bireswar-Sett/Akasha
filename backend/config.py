import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    # Hugging Face controller
    qwen_space: str = os.getenv("QWEN_SPACE", "")
    qwen_api_name: str = os.getenv("QWEN_API_NAME", "/analyze")
    hf_token: str = (
        os.getenv("HF_TOKEN", "")
        or os.getenv("HF_INFERENCE_API_KEY", "")
    )

    # Presigned URL lifetime
    signed_url_expiration_seconds: int = int(
        os.getenv("SIGNED_URL_EXPIRATION_SECONDS", "1800")
    )

    # AWS
    aws_region: str = os.getenv("AWS_REGION", "eu-north-1")
    aws_s3_bucket: str = os.getenv("AWS_S3_BUCKET", "")
    aws_role_arn: str = os.getenv("AWS_ROLE_ARN", "")
    aws_web_identity_audience: str = os.getenv(
        "AWS_WEB_IDENTITY_AUDIENCE", "https://sts.amazonaws.com"
    )
    aws_session_name: str = os.getenv("AWS_SESSION_NAME", "akasha-backend")

    # Cognito
    cognito_region: str = os.getenv("COGNITO_REGION", "eu-north-1")
    cognito_user_pool_id: str = os.getenv("COGNITO_USER_POOL_ID", "")
    cognito_client_id: str = os.getenv("COGNITO_CLIENT_ID", "")

    # Optional Gemini integration
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

    # Optional provider integrations
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    qwen_api_key: str = os.getenv("QWEN_API_KEY", "")
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")

    @property
    def is_qwen_configured(self) -> bool:
        return bool(self.qwen_space and self.hf_token)

    @property
    def is_aws_configured(self) -> bool:
        return bool(self.aws_region and self.aws_s3_bucket)

    @property
    def is_gemini_configured(self) -> bool:
        return bool(self.gemini_api_key)


settings = Settings()


def get_settings() -> Settings:
    return settings
