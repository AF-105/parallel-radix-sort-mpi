## Parallel Radix Sort using MPI

A distributed-memory parallel implementation of LSD (Least Significant Digit) 
Radix Sort written in C using MPI (Message Passing Interface). The algorithm 
distributes an unsorted integer array across multiple processes and sorts it 
in parallel with balanced load and stable ordering.

## Features

- Parallel Base-10 LSD Radix Sort implemented in C with MPI
- Distributes the unsorted array across processes using `MPI_Scatter` with a balanced N/P load per process
- Builds global digit-frequency awareness by combining per-process histograms with `MPI_Allgather`
- Computes exact, non-overlapping memory offsets through a global prefix-sum
- Performs all-to-all redistribution using `MPI_Alltoall` and `MPI_Alltoallv` to route variable-sized payloads
- Uses a local counting sort each pass to preserve stable intra-bucket order
- Achieves balanced load with no dynamic reallocation and measurable speedup over a single-core baseline as dataset size scales

## Tech Stack

- **Language:** C
- **Parallel Framework:** MPI (Message Passing Interface)
- **Domain:** Parallel & Distributed Computing

## How It Works

1. The root process distributes the unsorted integer array across all processes (`MPI_Scatter`).
2. Each process computes a local histogram of digit frequencies for the current digit.
3. Histograms are combined globally using `MPI_Allgather`.
4. A global prefix-sum determines exact, non-overlapping destination offsets.
5. Elements are redistributed across processes with `MPI_Alltoallv`.
6. A local counting sort preserves stable order within each bucket.
7. Steps repeat for each digit position until the array is fully sorted.
