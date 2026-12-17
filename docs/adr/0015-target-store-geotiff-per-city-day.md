# The target store is one band-interleaved int16 GeoTIFF per city-day, on local scratch

With meteorology as a conditioning vector (ADR 0011), statics held in RAM and shadows
derived on the GPU, the only time-varying spatial read per training sample is the UTCI
target patch. Its layout is the decision that sets dataloader cost — the current
dataloader pays ~3.4 s per patch decoding full-domain frames to crop one window.

**Layout.** One GeoTIFF per city and day, mirroring the reference's own files: 24 bands
(one per UTC hour), `INTERLEAVE=BAND`, 256² internal tiles, int16 at 0.01 °C (scale
100), nodata −32768 marking the roof mask, zstd level 3 with predictor 2, the city's
native UTM grid copied from the reference (ADR 0010). Stored on local `/scratch`.

**Measured** (prototype on branch `prototype/store-layout`, `prototypes/store_layout/`;
Napoli 2018-05-01..05, 256² patches at random hour and position, page cache evicted
before each run, 16 processes on NUMA node 0):

| layout | patch/s aligned | patch/s unaligned (p90) | files per city-year | size, 8 cities × 11 seasons |
|---|---|---|---|---|
| **this layout, /scratch** | **6,550** | **4,430 (4.1 ms)** | **153** | **~2.8 TB** |
| same layout on the NAS | 590 | 470 (75 ms) | 153 | ~2.8 TB |
| reference LERC GeoTIFFs read in place (NAS) | 634 | 308 (78 ms) | 153 | 0 |
| zarr-2, chunks (1 h, 256, 256), /scratch | 16,600 | 9,300 (1.4 ms) | ~2.5 M | ~4.7 TB |
| zarr-2, chunks (24 h, 256, 256), /scratch | 3,700 | 1,200 (19 ms) | ~100 k | ~4.7 TB |

Roughly 1000× faster than the current per-patch cost, and over 10× an indicative 4-GPU
training demand of a few hundred patches per second (an estimate, not a measurement).

## Considered options

- **Fine zarr chunks** are fastest but need ~700 files per hour of Napoli, over 10⁸ files
  for the full set; the first build attempt measured ~9 file creations per second on
  the NAS. Rejected on file count, not speed. (zarr-3 sharding would fix it but means
  upgrading zarr under the whole codebase.)
- **Reading the reference in place** needs no store at all and is almost fast enough,
  but its LERC tiles are pixel-interleaved — every tile decode carries all 24 hours —
  and it ties training throughput to a shared NAS with 50-100 ms tail latency. Kept as
  the fallback if scratch space is ever lost.
- **Day-chunked zarr** reads 24 hours to use one.

## Consequences

Ingestion is a per-file transcode from the reference: idempotent, embarrassingly
parallel, resumable at file granularity, and checkable file by file against the source.
int16 at 0.01 °C is an order of magnitude below the reference's own LERC error
(0.15 °C), so quantization adds no visible error. Unaligned patches cost ~1.5× aligned
ones; sampling may snap to the 256 grid if throughput ever binds. Forecast cycles use
the same format. Shadow cost is measured separately (ADR 0011) once GPUs are free.
