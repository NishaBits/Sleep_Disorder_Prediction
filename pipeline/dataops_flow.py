
from prefect import flow, task
from prefect.logging import get_run_logger

from pipeline.preprocess_data import preprocess_dataset
from pipeline.eda_analysis import run_eda


@task(name="Preprocess Sleep Dataset", log_prints=True)
def preprocessing_task():
    logger = get_run_logger()

    logger.info("Starting sleep dataset preprocessing.")

    output_file = preprocess_dataset()

    logger.info(f"Preprocessing completed. Output: {output_file}")

    return output_file


@task(name="Run Exploratory Data Analysis", log_prints=True)
def eda_task():
    logger = get_run_logger()

    logger.info("Starting exploratory data analysis.")

    results = run_eda()

    logger.info(
        f"EDA completed. Dataset shape: {results['dataset_shape']}"
    )

    logger.info(
        f"Total charts available: {results['chart_count']}"
    )

    return results


@flow(
    name="Sleep Disorder DataOps Pipeline",
    description=(
        "Automated preprocessing and exploratory data analysis "
        "for the Sleep Health and Lifestyle dataset."
    ),
    log_prints=True
)
def sleep_disorder_dataops():

    logger = get_run_logger()

    logger.info("========== DATAOPS PIPELINE STARTED ==========")

    preprocessing_result = preprocessing_task()

    eda_result = eda_task()

    logger.info(f"Processed dataset: {preprocessing_result}")

    logger.info(
        f"Dataset records: {eda_result['dataset_shape'][0]}"
    )

    logger.info(
        f"EDA charts available: {eda_result['chart_count']}"
    )

    logger.info("========== DATAOPS PIPELINE COMPLETED ==========")

    return {
        "processed_file": preprocessing_result,
        "dataset_shape": eda_result["dataset_shape"],
        "chart_count": eda_result["chart_count"]
    }


if __name__ == "__main__":
    sleep_disorder_dataops()
