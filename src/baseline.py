import polars as pl

# this file is responsible for recording the vegas odds, turned into win probablilty


# grabs the scheduale of regular games
schedules = pl.read_parquet("data/raw/schedules.parquet").filter(pl.col("game_type") == "REG")


# this function takes in a games odds and returns it as a probibility, ie -150 -> .6
def get_prob(col):
    odds = pl.col(col)
    return(
        # faviortes, ie -150
        pl.when(odds < 0).then(-odds / (-odds + 100))
        # underdogs, ie +150
        .when(odds > 0).then(100/(odds+100))
        .otherwise(None)
    )

# create the file to store this, and turn the odds into prob:
baselines = schedules.select("game_id", "home_moneyline", "away_moneyline",
                             get_prob("home_moneyline").alias("home_prob"),
                             get_prob("away_moneyline").alias("away_prob")
                            )

# becouse vegas takes a commission thier probablility adds up to over 1, so this removes that vig
baselines = baselines.with_columns((pl.col("home_prob") / (pl.col("home_prob") + pl.col("away_prob"))).alias("home_prob_vegas"))

# save the file:
baselines.write_parquet("data/processed/baselines.parquet")
print(baselines.head())
                             