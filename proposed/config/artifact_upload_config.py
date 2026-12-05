import json
import logging
from pydantic import BaseModel, Field


logger = logging.getLogger(__name__)


class ArtifactUploadConfig(BaseModel):
    """Configuration for zipping source code + results and uploading to Hugging Face."""

    enabled: bool = Field(
        default=True,
        description="Whether to zip and upload source code + results after training completes.",
    )
    source_dir: str = Field(
        default="/marimo/Tricascade_Waste_Classification",
        description="Project root directory containing source code and checkpoints to zip.",
    )
    zip_path: str = Field(
        default="/marimo/Tricascade_Waste_Classification.zip",
        description="Base path where the generated zip archive will be written.",
    )
    repo_id: str = Field(
        default="hoangphihung442004/Results_Tricascade_Waste",
        description="Target Hugging Face repository ID.",
    )
    repo_type: str = Field(
        default="dataset",
        description="Hugging Face repository type: 'dataset', 'model', or 'space'.",
    )
    revision: str = Field(
        default="baseline",
        description="Target branch/revision on the Hugging Face repository (must NOT be 'main' for baselines).",
    )
    path_in_repo: str = Field(
        default="Tricascade_Waste_Classification.zip",
        description="Base destination path inside the Hugging Face repository.",
    )
    create_repo: bool = Field(
        default=True,
        description="Create the Hugging Face repository and target branch if they do not exist.",
    )

    @classmethod
    def from_json(cls, path: str = "config/artifact_upload_config.json") -> "ArtifactUploadConfig":
        logger.info(f"Loading artifact upload configuration from JSON: '{path}'")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)
