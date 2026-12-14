import os
import time
import string
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pyarrow.dataset as ds
import dask.dataframe as dd

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

# ЗАДАЧА 1
np.random.seed(42)
n1 = 1_000_000

df_numpy = pd.DataFrame({
    'city': np.random.choice(['Moscow', 'Saint Petersburg', 'Kazan', 'Novosibirsk', 'Sochi'], size=n1),
    'category': np.random.choice(['Electronics', 'Clothing', 'Home & Garden', 'Sports', 'Books'], size=n1),
    'status': np.random.choice(['completed', 'pending', 'cancelled', 'shipped'], size=n1),
    'amount': np.round(np.random.uniform(100, 50000, size=n1), 2)
})

df_arrow = df_numpy.astype({
    'city': pd.ArrowDtype(pa.string()),
    'category': pd.ArrowDtype(pa.string()),
    'status': pd.ArrowDtype(pa.string()),
    'amount': pd.ArrowDtype(pa.float64())
})

mem_numpy_mb = df_numpy.memory_usage(deep=True).sum() / (1024 ** 2)
mem_arrow_mb = df_arrow.memory_usage(deep=True).sum() / (1024 ** 2)

t0 = time.perf_counter()
res_gb_numpy = df_numpy.groupby(['city', 'category'], observed=False)['amount'].mean()
t_gb_numpy = time.perf_counter() - t0

t0 = time.perf_counter()
res_gb_arrow = df_arrow.groupby(['city', 'category'], observed=False)['amount'].mean()
t_gb_arrow = time.perf_counter() - t0

df_task1_report = pd.DataFrame([
    {'Бэкенд': 'NumPy (object)', 'Память (МБ)': round(mem_numpy_mb, 2), 'Время groupby (сек)': round(t_gb_numpy, 5)},
    {'Бэкенд': 'Apache Arrow (ArrowDtype)', 'Память (МБ)': round(mem_arrow_mb, 2), 'Время groupby (сек)': round(t_gb_arrow, 5)}
])

print("ЗАДАЧА 1:")
print(df_task1_report)


# ЗАДАЧА 2
s_int_arrow = pd.Series([10, pd.NA, 30, 40, pd.NA], dtype='int64[pyarrow]')
s_str_alias = pd.Series(['alpha', 'beta', pd.NA], dtype='string[pyarrow]')
s_str_explicit = pd.Series(['alpha', 'beta', pd.NA], dtype=pd.ArrowDtype(pa.string()))

df_rt = pd.DataFrame({
    's_alias': s_str_alias,
    's_explicit': s_str_explicit,
    'num': pd.Series([1, 2, pd.NA], dtype=pd.ArrowDtype(pa.int64()))
})
df_rt.to_parquet('roundtrip_arrow.parquet', index=False)

df_rt_default = pd.read_parquet('roundtrip_arrow.parquet')
df_rt_pyarrow = pd.read_parquet('roundtrip_arrow.parquet', dtype_backend='pyarrow')

print("ЗАДАЧА 2:")
print("Series int64[pyarrow] с пропусками:")
print(s_int_arrow)
print(f"\nСравнение типов: 'string[pyarrow]' -> {s_str_alias.dtype} | pd.ArrowDtype(pa.string()) -> {s_str_explicit.dtype}")
print("\nТипы после обычного read_parquet():")
print(df_rt_default.dtypes)
print("\nТипы после read_parquet(dtype_backend='pyarrow'):")
print(df_rt_pyarrow.dtypes)


# ЗАДАЧА 3
external_arrow_table = pa.table({
    'event_id': pa.array([101, 102, 103, None], type=pa.int64()),
    'user_name': pa.array(['Alice', 'Bob', 'Charlie', 'Diana'], type=pa.string()),
    'created_at': pa.array(pd.to_datetime(['2026-01-10 12:00', '2026-01-11 14:30', '2026-01-12 09:15', '2026-01-13 18:45']), type=pa.timestamp('ns')),
    'is_vip': pa.array([True, False, True, None], type=pa.bool_())
})

df_std_conv = external_arrow_table.to_pandas()
df_arrow_conv = external_arrow_table.to_pandas(types_mapper=pd.ArrowDtype)

print("ЗАДАЧА 3:")
print("Обычный to_pandas() (int и bool превратились в float64/object из-за None):")
print(df_std_conv.dtypes)
print("\nto_pandas(types_mapper=pd.ArrowDtype) (типы сохранены нативно):")
print(df_arrow_conv.dtypes)
print(df_arrow_conv)


# ЗАДАЧА 4
n4 = 200_000
letters = np.array(list(string.ascii_lowercase))

lengths = np.random.randint(20, 51, size=n4)
raw_chars = ''.join(np.random.choice(letters, size=lengths.sum()))
offsets = np.concatenate([[0], np.cumsum(lengths)])
descriptions = np.array([raw_chars[offsets[i]:offsets[i+1]] for i in range(n4)], dtype=object)
mask_none = np.random.rand(n4) < 0.15
descriptions[mask_none] = None

df_gen4 = pd.DataFrame({
    'id': np.arange(1, n4 + 1),
    'category': np.random.choice(['A', 'B', 'C', 'D'], size=n4),
    'description': descriptions,
    'value': np.round(np.random.uniform(-500, 1500, size=n4), 4)
})
df_gen4.to_csv('lab_data.csv', index=False)

df_csv_std = pd.read_csv('../вкс4/lab_data.csv')
df_csv_pa = pd.read_csv('../вкс4/lab_data.csv', dtype_backend='pyarrow')

mem_std4 = df_csv_std.memory_usage(deep=True).sum() / (1024 ** 2)
mem_pa4 = df_csv_pa.memory_usage(deep=True).sum() / (1024 ** 2)

print("ЗАДАЧА 4:")
print(f"Стандартный read_csv: {mem_std4:.2f} МБ | PyArrow-бэкенд: {mem_pa4:.2f} МБ")
print("\nТипы стандартного DataFrame:")
print(df_csv_std.dtypes)
print("\nТипы PyArrow DataFrame:")
print(df_csv_pa.dtypes)


# ЗАДАЧА 5
arrow_table5 = pa.Table.from_pandas(df_csv_pa, preserve_index=False)

cond_val = pc.greater(arrow_table5['value'], 0)
cond_cat = pc.not_equal(arrow_table5['category'], 'D')
filtered_table5 = arrow_table5.filter(pc.and_(cond_val, cond_cat))

grouped_table5 = filtered_table5.group_by('category').aggregate([('value', 'mean')])

df_res5 = grouped_table5.to_pandas(types_mapper=pd.ArrowDtype).sort_values('category').reset_index(drop=True)

print("ЗАДАЧА 5:")
print(f"Схема таблицы:\n{arrow_table5.schema}")
print(f"Строк до фильтрации: {arrow_table5.num_rows} | после фильтрации: {filtered_table5.num_rows}")
print("\nРезультат агрегации (среднее value по категориям):")
print(df_res5)
print("\nТипы столбцов результата (все являются ArrowDtype):")
print(df_res5.dtypes)


# ЗАДАЧА 6
n6 = 300_000
df_sales = pd.DataFrame({
    'order_id': np.arange(1, n6 + 1),
    'region': np.random.choice(['North', 'South', 'West', 'East'], size=n6),
    'order_date': pd.to_datetime('2023-01-01') + pd.to_timedelta(np.random.randint(0, 730, size=n6), unit='D'),
    'amount': np.round(np.random.uniform(50, 1200, size=n6), 2),
    'customer': 'cust_' + pd.Series(np.random.randint(1, 50000, size=n6)).astype(str)
})
df_sales['year'] = df_sales['order_date'].dt.year

if os.path.exists('../вкс4/sales_parquet'):
    import shutil
    shutil.rmtree('../вкс4/sales_parquet')

table_sales = pa.Table.from_pandas(df_sales, preserve_index=False)
pq.write_to_dataset(table_sales, root_path='../вкс4/sales_parquet', partition_cols=['region', 'year'])

df_pq_filtered = pd.read_parquet(
    'sales_parquet',
    filters=[('region', '==', 'North'), ('amount', '>', 500)],
    dtype_backend='pyarrow'
)

dataset_sales = ds.dataset('sales_parquet', format='parquet', partitioning='hive')
fragments_all = list(dataset_sales.get_fragments())
fragments_north = list(dataset_sales.get_fragments(filter=(ds.field('region') == 'North')))

filtered_ds_table = dataset_sales.to_table(filter=(ds.field('region') == 'North') & (ds.field('amount') > 500))
df_ds_filtered = filtered_ds_table.to_pandas(types_mapper=pd.ArrowDtype)

print("ЗАДАЧА 6:")
print(f"Фрагментов всего: {len(fragments_all)} | после фильтра region == 'North': {len(fragments_north)}")
print(f"Строк через pd.read_parquet: {len(df_pq_filtered)} | через Arrow Dataset: {len(df_ds_filtered)}")
print(df_ds_filtered.head())


# ЗАДАЧА 7
n7 = 5_000_000
df_big = pd.DataFrame({
    'group_id': np.random.choice(['G1', 'G2', 'G3', 'G4', 'G5', 'G6', 'G7', 'G8'], size=n7),
    'metric_a': np.random.uniform(0, 1000, size=n7),
    'metric_b': np.random.randint(1, 100, size=n7)
})
df_big.to_parquet('big_5m.parquet', index=False)

t0 = time.perf_counter()
df_pd_big = pd.read_parquet('big_5m.parquet')
res_pd_big = df_pd_big[df_pd_big['metric_a'] > 500].groupby('group_id')['metric_b'].mean()
t_pd_big = time.perf_counter() - t0
del df_pd_big

t0 = time.perf_counter()
ddf_big = dd.read_parquet('big_5m.parquet', blocksize='32MB')
lazy_query = ddf_big[ddf_big['metric_a'] > 500].groupby('group_id')['metric_b'].mean()
res_dask_big = lazy_query.compute()
t_dask_big = time.perf_counter() - t0

print("ЗАДАЧА 7:")
print(f"Количество партиций в Dask: {ddf_big.npartitions}")
print(f"Время pandas: {t_pd_big:.4f} сек | Время Dask: {t_dask_big:.4f} сек")
print(res_dask_big.sort_index())


# ЗАДАЧА 8
print("=== ЗАДАЧА 8: Modin (drop-in ускорение pandas) ===")
try:
    os.environ['MODIN_ENGINE'] = 'dask'
    import modin.pandas as mpd

    t0 = time.perf_counter()
    df_pd_8 = pd.read_parquet('big_5m.parquet')
    _ = df_pd_8.groupby('group_id')['metric_a'].agg(['count', 'mean', 'max'])
    t_pd_8 = time.perf_counter() - t0
    del df_pd_8

    t0 = time.perf_counter()
    mdf_8 = mpd.read_parquet('big_5m.parquet')
    res_modin_8 = mdf_8.groupby('group_id')['metric_a'].agg(['count', 'mean', 'max'])
    t_modin_8 = time.perf_counter() - t0

    print(f"Время обычного pandas: {t_pd_8:.4f} сек | Время Modin (engine=dask): {t_modin_8:.4f} сек")
    print(res_modin_8)
except ImportError:
    print("Библиотека modin не установлена (для запуска выполните: pip install modin).")
    print("Для работы с данными больше RAM в Modin достаточно заменить импорт на 'import modin.pandas as pd' —")
    print("Modin автоматически разбивает DataFrame на блоки и использует out-of-core выгрузку на диск.")


# ЗАДАЧА 9
t0 = time.perf_counter()
df9_np = pd.read_parquet('big_5m.parquet')
res9_np = df9_np[df9_np['metric_a'] > 300].groupby('group_id', as_index=False)['metric_a'].mean()
t9_np = time.perf_counter() - t0
mem9_np = df9_np.memory_usage(deep=True).sum() / (1024 ** 2)
del df9_np

t0 = time.perf_counter()
df9_pa = pd.read_parquet('big_5m.parquet', dtype_backend='pyarrow')
res9_pa = df9_pa[df9_pa['metric_a'] > 300].groupby('group_id', as_index=False)['metric_a'].mean()
t9_pa = time.perf_counter() - t0
mem9_pa = df9_pa.memory_usage(deep=True).sum() / (1024 ** 2)
del df9_pa

t0 = time.perf_counter()
ddf9_pa = dd.read_parquet('big_5m.parquet', dtype_backend='pyarrow', blocksize='32MB')
res9_dask_pa = (
    ddf9_pa[ddf9_pa['metric_a'] > 300]
    .groupby('group_id')['metric_a']
    .mean()
    .compute()
    .reset_index()
)
t9_dask_pa = time.perf_counter() - t0

df_task9_summary = pd.DataFrame([
    {'Вариант': '1. Классический pandas (NumPy)', 'Время (сек)': round(t9_np, 4), 'Память DataFrame (МБ)': round(mem9_np, 2)},
    {'Вариант': '2. pandas + Arrow (pyarrow)', 'Время (сек)': round(t9_pa, 4), 'Память DataFrame (МБ)': round(mem9_pa, 2)},
    {'Вариант': '3. Dask + Arrow (pyarrow)', 'Время (сек)': round(t9_dask_pa, 4), 'Память DataFrame (МБ)': 'По партициям (низкая)'}
])

print("ЗАДАЧА 9:")
print(df_task9_summary)
print("\nИтоговый результат агрегации (Dask + Arrow):")
print(res9_dask_pa.sort_values('group_id').reset_index(drop=True))