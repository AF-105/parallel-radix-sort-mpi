#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int get_max(int *arr, int n) {
    int max = arr[0];
    for (int i = 1; i < n; i++)
        if (arr[i] > max) max = arr[i];
    return max;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int total_n = 100;
    int local_n  = total_n / size;

    if (total_n % size != 0) {
        if (rank == 0)
            printf("Error: total_n (%d) must be divisible by size (%d).\n", total_n, size);
        MPI_Finalize();
        return 1;
    }

    int *global_arr = NULL;
    int *local_arr  = (int*)malloc(local_n * sizeof(int));

    
    if (rank == 0) {
        global_arr = (int*)malloc(total_n * sizeof(int));
        srand(time(NULL));
        for (int i = 0; i < total_n; i++)
            global_arr[i] = rand() % 100;

        printf("Original Array:\n");
        for (int i = 0; i < total_n; i++) printf("%d ", global_arr[i]);
        printf("\n");
    }

    double start_time = MPI_Wtime();
    MPI_Scatter(global_arr, local_n, MPI_INT,
                local_arr,  local_n, MPI_INT, 0, MPI_COMM_WORLD);

   
    int local_max = get_max(local_arr, local_n);
    int global_max;
    MPI_Allreduce(&local_max, &global_max, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    for (int exp = 1; global_max / exp > 0; exp *= 10) {

        int local_counts[10] = {0};
        for (int i = 0; i < local_n; i++)
            local_counts[(local_arr[i] / exp) % 10]++;

        
        int *all_counts = (int*)malloc(size * 10 * sizeof(int));
        MPI_Allgather(local_counts, 10, MPI_INT,
                      all_counts,   10, MPI_INT, MPI_COMM_WORLD);

       
        
        int *global_prefix = (int*)calloc(10 * size, sizeof(int));

    
        int running = 0;
        for (int d = 0; d < 10; d++) {
            for (int p = 0; p < size; p++) {
                global_prefix[d * size + p] = running;
                running += all_counts[p * 10 + d];
            }
        }
        
        int *send_counts = (int*)calloc(size, sizeof(int));
        int *send_displs = (int*)calloc(size, sizeof(int));

       
        int digit_offset[10];
        for (int d = 0; d < 10; d++)
            digit_offset[d] = global_prefix[d * size + rank];

        /* first pass: count how many go to each target */
        int *temp_dest = (int*)malloc(local_n * sizeof(int));
        for (int i = 0; i < local_n; i++) {
            int d   = (local_arr[i] / exp) % 10;
            int gp  = digit_offset[d]++;
            int tgt = gp / local_n;
            if (tgt >= size) tgt = size - 1;
            temp_dest[i] = tgt;
            send_counts[tgt]++;
        }

        send_displs[0] = 0;
        for (int i = 1; i < size; i++)
            send_displs[i] = send_displs[i-1] + send_counts[i-1];

       
        int *send_buf  = (int*)malloc(local_n * sizeof(int));
        int *pack_pos  = (int*)malloc(size * sizeof(int));
        for (int i = 0; i < size; i++) pack_pos[i] = send_displs[i];

        
        for (int d = 0; d < 10; d++)
            digit_offset[d] = global_prefix[d * size + rank];

        for (int i = 0; i < local_n; i++) {
            int d   = (local_arr[i] / exp) % 10;
            int gp  = digit_offset[d]++;
            int tgt = gp / local_n;
            if (tgt >= size) tgt = size - 1;
            send_buf[pack_pos[tgt]++] = local_arr[i];
        }

        int *recv_counts = (int*)malloc(size * sizeof(int));
        int *recv_displs = (int*)malloc(size * sizeof(int));

        MPI_Alltoall(send_counts, 1, MPI_INT,
                     recv_counts, 1, MPI_INT, MPI_COMM_WORLD);

        recv_displs[0] = 0;
        for (int i = 1; i < size; i++)
            recv_displs[i] = recv_displs[i-1] + recv_counts[i-1];

        /* temporary receive buffer (may receive local_n elements) */
        int *recv_buf = (int*)malloc(local_n * sizeof(int));

        MPI_Alltoallv(send_buf,  send_counts, send_displs, MPI_INT,
                      recv_buf, recv_counts, recv_displs, MPI_INT,
                      MPI_COMM_WORLD);

    
        int bucket_count[10] = {0};
        for (int i = 0; i < local_n; i++)
            bucket_count[(recv_buf[i] / exp) % 10]++;

        int bucket_start[10] = {0};
        for (int d = 1; d < 10; d++)
            bucket_start[d] = bucket_start[d-1] + bucket_count[d-1];

        for (int i = 0; i < local_n; i++) {
            int d = (recv_buf[i] / exp) % 10;
            local_arr[bucket_start[d]++] = recv_buf[i];
        }

        free(all_counts);
        free(global_prefix);
        free(send_counts);
        free(send_displs);
        free(temp_dest);
        free(send_buf);
        free(pack_pos);
        free(recv_counts);
        free(recv_displs);
        free(recv_buf);
    }

    double end_time = MPI_Wtime();


    MPI_Gather(local_arr,   local_n, MPI_INT,
               global_arr, local_n, MPI_INT, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Time: %f seconds\n", end_time - start_time);

        int sorted = 1;
        for (int i = 0; i < total_n - 1; i++) {
            if (global_arr[i] > global_arr[i+1]) { sorted = 0; break; }
        }

        if (sorted) {
            printf("Success: Array is perfectly sorted!\nSorted Array:\n");
        } else {
            printf("Failure: Array is NOT sorted.\nHere is what array looks like\n");
        }
        for (int i = 0; i < total_n; i++) printf("%d ", global_arr[i]);
        printf("\n");

        free(global_arr);
    }

    free(local_arr);
    MPI_Finalize();
    return 0;
}
