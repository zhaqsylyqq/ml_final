# Final project. 23B031056 Abdimutalipov Zhaxylyk, 23B030302 Kydyrbek Yerkezhan
# data checks before training. if something is wrong, training stops. run: python -m src.validate

import pandas as pd
import pandera.pandas as pa

SCHEMA = pa.DataFrameSchema({
    "ad_id": pa.Column(int, unique=True),
    "source": pa.Column(str, pa.Check.isin(["toyota_2026", "allcars_2026", "allcars_2025", "kaggle_2025",
                                              "allcars_2024", "kaggle_2020"])),
    "snap_year": pa.Column(int, pa.Check.in_range(2020, 2026)),
    "model": pa.Column(str, pa.Check.str_length(3, 60)),
    "year": pa.Column(float, pa.Check.in_range(1930, 2027), coerce=True, nullable=True),
    "price": pa.Column(float, pa.Check.ge(0), coerce=True, nullable=True),
    "mileage": pa.Column(float, pa.Check.ge(0), coerce=True, nullable=True),
})


def check_filled_values(df):
    # one source must not have one very popular mileage (it means the author filled missing values)
    problems = []
    for name, part in df[df["mileage"] > 1000].groupby("source"):
        top = part["mileage"].value_counts(normalize=True).iloc[0]
        if top > 0.05:
            problems.append(f"{name}: one mileage value is {top:.0%} of ads")
        # 200 000 is often written by hand, but 242 857 cant be popular. it means a formula
        km = part["mileage"]
        strange = km[(km % 500 != 0) & (km.astype(int).astype(str).map(lambda x: len(set(x))) > 2) & (km != 123456)]
        if len(strange) and strange.value_counts().iloc[0] > max(5, 0.005 * len(km)):
            problems.append(f"{name}: not round value {strange.value_counts().index[0]:.0f} is too popular")
    return problems


def check_age_line(df):
    # older cars must have more mileage in every source, else year or mileage is broken
    problems = []
    df = df[df["mileage"].between(1000, 900000)].assign(age=df["snap_year"] - df["year"])
    for name, part in df.groupby("source"):
        young = part.loc[part["age"].between(2, 4), "mileage"].median()
        old = part.loc[part["age"].between(10, 12), "mileage"].median()
        if not old > 1.5 * young:
            problems.append(f"{name}: mileage doesnt grow with age ({young:.0f} -> {old:.0f})")
    return problems


def validate(df):
    SCHEMA.validate(df, lazy=True)
    problems = check_filled_values(df) + check_age_line(df)
    if problems:
        raise ValueError("bad data: " + "; ".join(problems))
    return True


if __name__ == "__main__":
    data = pd.read_csv("data/listings.csv")
    validate(data)
    print("data is ok:", len(data), "rows")
