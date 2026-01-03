"""
Model Registry Management Utilities

This module provides utilities for managing MLflow Model Registry operations.
"""

import argparse
from pathlib import Path
from typing import Optional

from loguru import logger

from .trackers import MLflowTracker


def list_model_versions(model_name: str, tracking_uri: Optional[str] = None) -> None:
    """
    List all versions of a registered model.

    Args:
        model_name: Name of the registered model
        tracking_uri: Optional MLflow tracking URI
    """
    tracker = MLflowTracker(tracking_uri=tracking_uri)
    versions = tracker.list_model_versions(model_name)

    if not versions:
        logger.info(f"No versions found for model '{model_name}'")
        return

    logger.info(f"Model versions for '{model_name}':")
    print(f"{'Version':<8} {'Stage':<12} {'Created':<20} {'Run ID':<36}")
    print("-" * 80)

    for version in sorted(versions, key=lambda x: int(x['version']), reverse=True):
        created_date = version['creation_timestamp'] // 1000  # Convert to seconds
        from datetime import datetime
        created_str = datetime.fromtimestamp(created_date).strftime('%Y-%m-%d %H:%M:%S')

        print(f"{version['version']:<8} {version['stage']:<12} {created_str:<20} {version['run_id'][:36]:<36}")


def transition_model_stage(
    model_name: str,
    version: str,
    stage: str,
    archive_existing: bool = False,
    tracking_uri: Optional[str] = None
) -> None:
    """
    Transition a model version to a different stage.

    Args:
        model_name: Name of the registered model
        version: Model version number or "latest"
        stage: Target stage ("Development", "Staging", "Production", "Archived")
        archive_existing: Whether to archive existing versions in target stage
        tracking_uri: Optional MLflow tracking URI
    """
    tracker = MLflowTracker(tracking_uri=tracking_uri)

    success = tracker.transition_model_stage(
        model_name=model_name,
        version=version,
        stage=stage,
        archive_existing_versions=archive_existing
    )

    if success:
        logger.info(f"Successfully transitioned {model_name} version {version} to {stage}")
        if archive_existing:
            logger.info("Existing versions in target stage were archived")
    else:
        logger.error(f"Failed to transition {model_name} version {version} to {stage}")


def get_model_uri(
    model_name: str,
    stage: str = "Production",
    version: Optional[str] = None,
    tracking_uri: Optional[str] = None
) -> None:
    """
    Get the URI for a registered model.

    Args:
        model_name: Name of the registered model
        stage: Stage of the model
        version: Specific version number
        tracking_uri: Optional MLflow tracking URI
    """
    tracker = MLflowTracker(tracking_uri=tracking_uri)
    uri = tracker.get_model_uri(model_name=model_name, stage=stage, version=version)

    if uri:
        logger.info(f"Model URI: {uri}")
        print(uri)
    else:
        logger.error(f"Could not find model '{model_name}' in stage '{stage}'" + (f" version {version}" if version else ""))


def main():
    """Main CLI interface for model registry operations."""
    parser = argparse.ArgumentParser(description="MLflow Model Registry Management")
    parser.add_argument("--tracking-uri", help="MLflow tracking server URI")

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # List versions command
    list_parser = subparsers.add_parser("list", help="List model versions")
    list_parser.add_argument("model_name", help="Name of the registered model")

    # Transition command
    transition_parser = subparsers.add_parser("transition", help="Transition model stage")
    transition_parser.add_argument("model_name", help="Name of the registered model")
    transition_parser.add_argument("version", help="Model version or 'latest'")
    transition_parser.add_argument("stage", choices=["Development", "Staging", "Production", "Archived"],
                                   help="Target stage")
    transition_parser.add_argument("--archive-existing", action="store_true",
                                   help="Archive existing versions in target stage")

    # Get URI command
    uri_parser = subparsers.add_parser("uri", help="Get model URI")
    uri_parser.add_argument("model_name", help="Name of the registered model")
    uri_parser.add_argument("--stage", default="Production",
                            choices=["Development", "Staging", "Production"],
                            help="Model stage (default: Production)")
    uri_parser.add_argument("--version", help="Specific version number")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    try:
        if args.command == "list":
            list_model_versions(args.model_name, args.tracking_uri)
        elif args.command == "transition":
            transition_model_stage(
                model_name=args.model_name,
                version=args.version,
                stage=args.stage,
                archive_existing=args.archive_existing,
                tracking_uri=args.tracking_uri
            )
        elif args.command == "uri":
            get_model_uri(
                model_name=args.model_name,
                stage=args.stage,
                version=args.version,
                tracking_uri=args.tracking_uri
            )
    except Exception as e:
        logger.error(f"Command failed: {e}")
        exit(1)


if __name__ == "__main__":
    main()
