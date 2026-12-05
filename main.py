import runpy


def main():

    runpy.run_module(
            "notebooks.EDA",
            run_name="__main__"
        )
    
    print("Data cleaning and feature engineering finished ")

    runpy.run_module(
        "src.models.xgb_model",
        run_name="__main__"
    )

    runpy.run_module(
        "src.models.mlp_model",
        run_name="__main__"
    )

    runpy.run_module(
        "src.models.extra_model",
        run_name="__main__"
    )

    runpy.run_module(
        "src.models.rf_model",
        run_name="__main__"
    )

    runpy.run_module(
        "src.error_analysis",
        run_name="__main__"
    )

    runpy.run_module(
        "src.models.expert_training",
        run_name="__main__"
    )

    runpy.run_module(
        "src.models.meta_model_training",
        run_name="__main__"
    )

    runpy.run_module(
        "scripts.predict",
        run_name="__main__"
    )

    print("Pipeline Completed!")


if __name__ == "__main__":

    main()