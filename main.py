"""
main.py
-------
Poori pipeline ek command mein chalata hai:

    python main.py                 -> sab steps (generate -> clean -> eda -> train -> charts -> risk)
    python main.py --step clean    -> sirf ek step

Steps: generate, clean, eda, train, visualize, risk, all
Dashboard alag se chalta hai:   streamlit run app.py
"""

import argparse
import time

from src import data_cleaning, eda, generate_dataset, model_training, risk_detection, visualization


def banner(text):
    print("\n" + "#" * 70)
    print(f"# {text}")
    print("#" * 70)


def run_generate():
    banner("STEP 1/6: Synthetic dataset generation")
    generate_dataset.main()


def run_clean():
    banner("STEP 2/6: Data cleaning & preprocessing")
    data_cleaning.main()


def run_eda():
    banner("STEP 3/6: Exploratory Data Analysis")
    eda.main()


def run_train():
    banner("STEP 4/6: Machine Learning model training")
    model_training.main()


def run_visualize():
    banner("STEP 5/6: Data visualization (10 charts)")
    visualization.main()


def run_risk():
    banner("STEP 6/6: Student risk detection")
    risk_detection.main()


# Order important hai: train, visualize se pehle (feature importance chart ke liye)
STEPS = {
    "generate": run_generate,
    "clean": run_clean,
    "eda": run_eda,
    "train": run_train,
    "visualize": run_visualize,
    "risk": run_risk,
}


def main():
    parser = argparse.ArgumentParser(description="Student Performance Analysis System (Synthetic data)")
    parser.add_argument("--step", default="all", choices=["all"] + list(STEPS),
                        help="Kaunsa step chalana hai (default: all)")
    args = parser.parse_args()

    start = time.time()
    to_run = STEPS.values() if args.step == "all" else [STEPS[args.step]]
    for func in to_run:
        func()

    print(f"\nDone! Total time: {time.time() - start:.1f} seconds")
    if args.step == "all":
        print("Ab dashboard chalao:   streamlit run app.py")


if __name__ == "__main__":
    main()
