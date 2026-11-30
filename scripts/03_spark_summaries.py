"""summary statistics of the cleaned imos data with spark sql (local mode).

outputs:
  results/tables/imos_overview.csv       rows, years, flag shares per site + variable
  results/tables/imos_coverage.csv       good readings per site per year
  results/tables/imos_flag_location.csv  are flagged readings in or out of the water?
  results/tables/daily_range_reef_vs_tank.csv   first look at rq3
  cs523_data/imos_hourly_normals.parquet  "normal for this hour" per site/depth/month
"""
import time

from pyspark.sql import SparkSession

from config import CLEAN_IMOS, DATA, TABLES, TANK


def main():
    spark = (SparkSession.builder.master("local[*]").appName("imos-summaries")
             .config("spark.driver.memory", "6g")
             .config("spark.ui.showConsoleProgress", "false")
             .getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    t0 = time.time()

    # on windows spark cannot list folders without extra hadoop tools, so
    # list files in python. basepath lets spark still read site=... partition column.
    files = [str(f) for f in CLEAN_IMOS.glob("site=*/*.parquet")]
    (spark.read.option("basePath", str(CLEAN_IMOS)).parquet(*files)
          .createOrReplaceTempView("imos"))
    spark.read.parquet(str(TANK / "readings.parquet")).createOrReplaceTempView("tank")

    # australian east coast time is utc+10, gbr has no daylight saving
    spark.sql("""
        CREATE OR REPLACE TEMP VIEW imos_local AS
        SELECT *, time + INTERVAL 10 HOURS AS local_time FROM imos
    """)

    overview = spark.sql("""
        SELECT site, variable,
               COUNT(DISTINCT deployment)  AS deployments,
               COUNT(DISTINCT file_id)     AS instruments,
               -- in-water only: one 2007 logger has a broken clock on deck (1980, 2116)
               YEAR(MIN(CASE WHEN in_water THEN time END)) AS first_year,
               YEAR(MAX(CASE WHEN in_water THEN time END)) AS last_year,
               SUM(n_raw)                  AS raw_readings,
               COUNT(*)                    AS rows_10min,
               ROUND(AVG(CASE WHEN quality = 0  THEN 1 ELSE 0 END) * 100, 2) AS pct_good,
               ROUND(AVG(CASE WHEN quality = 1  THEN 1 ELSE 0 END) * 100, 2) AS pct_suspect,
               ROUND(AVG(CASE WHEN quality = 2  THEN 1 ELSE 0 END) * 100, 2) AS pct_bad,
               ROUND(AVG(CASE WHEN quality = -1 THEN 1 ELSE 0 END) * 100, 2) AS pct_unchecked
        FROM imos
        GROUP BY site, variable
        ORDER BY site, variable
    """).toPandas()

    # good in-water readings per site and year (for coverage figure)
    coverage = spark.sql("""
        SELECT site, YEAR(time) AS year, variable, COUNT(*) AS good_rows
        FROM imos
        WHERE quality = 0 AND in_water
        GROUP BY site, YEAR(time), variable
        ORDER BY site, year
    """).toPandas()

    # check bad flag distribution: in-water vs on-deck
    flag_location = spark.sql("""
        SELECT variable,
               COUNT(*) AS rows_10min,
               SUM(CASE WHEN quality >= 1 THEN 1 ELSE 0 END)                    AS flagged,
               SUM(CASE WHEN quality >= 1 AND NOT in_water THEN 1 ELSE 0 END)   AS flagged_out_of_water,
               SUM(CASE WHEN quality >= 1 AND in_water THEN 1 ELSE 0 END)       AS flagged_in_water,
               SUM(CASE WHEN quality >= 1 AND in_water THEN 1 ELSE 0 END) * 100.0
                   / SUM(CASE WHEN in_water THEN 1 ELSE 0 END)                  AS pct_flagged_in_water
        FROM imos
        GROUP BY variable
        ORDER BY variable
    """).toPandas()

    # "normal for this hour": mean and spread of good in-water readings for
    # each site, depth, month and local hour. used later as model feature.
    normals = spark.sql("""
        SELECT site, depth_m, variable,
               MONTH(local_time) AS month,
               HOUR(local_time)  AS hour,
               AVG(value)        AS mean,
               STDDEV(value)     AS std,
               COUNT(*)          AS n
        FROM imos_local
        WHERE quality = 0 AND in_water
        GROUP BY site, depth_m, variable, MONTH(local_time), HOUR(local_time)
    """).toPandas()

    # first look at rq3: daily swing in real reef vs simulated tanks in aquarium units (f, ph, sg).
    # only shallow instruments (30 m or less) where corals live.
    daily_range = spark.sql("""
        WITH reef_days AS (
            SELECT variable, file_id, TO_DATE(local_time) AS day,
                   MAX(aquarium_value) - MIN(aquarium_value) AS daily_range,
                   COUNT(*) AS n
            FROM imos_local
            WHERE quality = 0 AND in_water AND (depth_m <= 30 OR site = 'GBRWIS')
            GROUP BY variable, file_id, TO_DATE(local_time)
        ),
        tank_days AS (
            SELECT variable, tank_id, TO_DATE(time) AS day,
                   MAX(value) - MIN(value) AS daily_range,
                   COUNT(*) AS n
            FROM tank
            WHERE label = 'clean'
            GROUP BY variable, tank_id, TO_DATE(time)
        ),
        both AS (
            -- only full days: 130 of 144 readings, or 8 for the 3-hourly pH mooring
            SELECT 'reef (<= 30 m)' AS source, variable, daily_range FROM reef_days
            WHERE n >= CASE WHEN variable = 'ph' THEN 8 ELSE 130 END
            UNION ALL
            SELECT 'simulated tank', variable, daily_range FROM tank_days WHERE n >= 130
        )
        SELECT variable, source,
               COUNT(*)                                AS days,
               PERCENTILE_APPROX(daily_range, 0.5)     AS median_daily_range,
               PERCENTILE_APPROX(daily_range, 0.9)     AS p90_daily_range,
               PERCENTILE_APPROX(daily_range, 0.99)    AS p99_daily_range
        FROM both
        GROUP BY variable, source
        ORDER BY variable, source
    """).toPandas()

    spark.stop()

    TABLES.mkdir(parents=True, exist_ok=True)
    overview.to_csv(TABLES / "imos_overview.csv", index=False)
    coverage.to_csv(TABLES / "imos_coverage.csv", index=False)
    flag_location.to_csv(TABLES / "imos_flag_location.csv", index=False)
    daily_range.to_csv(TABLES / "daily_range_reef_vs_tank.csv", index=False)
    normals.to_parquet(DATA / "imos_hourly_normals.parquet", index=False)

    print(overview.to_string())
    print(flag_location.to_string())
    print(daily_range.to_string())
    print(f"{len(normals):,} hourly-normal rows")
    print(f"Spark took {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
