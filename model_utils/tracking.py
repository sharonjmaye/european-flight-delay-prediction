import sqlite3
from pathlib import Path


def backup_mlflow_database(db_path, bucket, blob_name):

    db_path = Path(db_path)
    backup_path = db_path.with_name("mlflow_backup.db")

    # Create SQLite backup
    with sqlite3.connect(db_path) as source:
        with sqlite3.connect(backup_path) as destination:
            source.backup(destination)

    # Upload backup to GCS
    blob = bucket.blob(blob_name)
    blob.upload_from_filename(str(backup_path))
    blob.reload()

    print(f"MLflow database backed up: {blob.size:,} bytes")

    backup_path.unlink()