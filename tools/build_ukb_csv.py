import os
import pandas as pd
from sklearn.model_selection import train_test_split


DATA_ROOT = "/mnt/usb/data"

LEFT_DIR = os.path.join(DATA_ROOT, "ukb_fundus_left")
RIGHT_DIR = os.path.join(DATA_ROOT, "ukb_fundus_right")

AGE_CSV = "/mnt/usb1/project/RLDL-ukb/eid_age.csv"

OUTPUT_CSV = os.path.join(DATA_ROOT, "ukb_retinal_age_split.csv")


def collect_images(folder, prefix):
    records = []

    for f in os.listdir(folder):
        if not f.endswith(".png"):
            continue

        eid = int(f.split("_")[0])

        records.append(
            {
                "id": eid,
                "filename": f"{prefix}/{f}"
            }
        )

    return records


def main():

    print("Collect images...")

    images = []

    images.extend(
        collect_images(
            LEFT_DIR,
            "ukb_fundus_left"
        )
    )

    images.extend(
        collect_images(
            RIGHT_DIR,
            "ukb_fundus_right"
        )
    )

    df_img = pd.DataFrame(images)

    print("Images:", len(df_img))
    print("Participants:", df_img.id.nunique())


    print("Load age...")

    df_age = pd.read_csv(AGE_CSV)

    df_age["eid"] = df_age["eid"].astype(int)


    df = df_img.merge(
        df_age,
        left_on="id",
        right_on="eid",
        how="inner"
    )

    df = df.drop(columns=["eid"])

    df = df.rename(
        columns={
            "age": "label"
        }
    )

    df["data_source"] = "UKB"


    print("Matched images:", len(df))
    print("Matched participants:", df.id.nunique())


    # ==========================
    # participant level split
    # ==========================

    ids = df.id.unique()


    train_ids, temp_ids = train_test_split(
        ids,
        test_size=0.2,
        random_state=42
    )


    val_ids, test_ids = train_test_split(
        temp_ids,
        test_size=0.5,
        random_state=42
    )


    train_ids = set(train_ids)
    val_ids = set(val_ids)
    test_ids = set(test_ids)


    def assign_split(eid):

        if eid in train_ids:
            return "train"

        elif eid in val_ids:
            return "validation"

        else:
            return "test"


    df["split"] = df.id.apply(assign_split)


    df = df[
        [
            "id",
            "filename",
            "label",
            "data_source",
            "split"
        ]
    ]


    df.to_csv(
        OUTPUT_CSV,
        index=False
    )


    print(df.head())

    print("\nImage distribution:")
    print(df.split.value_counts())

    print("\nParticipant distribution:")
    print(df.groupby("split").id.nunique())

    print("\nSaved:", OUTPUT_CSV)


if __name__ == "__main__":
    main()
