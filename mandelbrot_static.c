#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define WIDTH 640
#define HEIGHT 480
#define MAX_ITER 255

struct complex {
    double real;
    double imag;
};

int cal_pixel(struct complex c) {
    double z_real = 0, z_imag = 0;
    double z_real2, z_imag2, lengthsq;
    int iter = 0;

    do {
        z_real2 = z_real * z_real;
        z_imag2 = z_imag * z_imag;

        z_imag = 2 * z_real * z_imag + c.imag;
        z_real = z_real2 - z_imag2 + c.real;

        lengthsq = z_real2 + z_imag2;
        iter++;
    }
    while (iter < MAX_ITER && lengthsq < 4.0);

    return iter;
}

void save_pgm(const char *filename, int *data) {
    FILE *f = fopen(filename, "w");
    fprintf(f, "P2\n%d %d\n255\n", WIDTH, HEIGHT);

    for (int i = 0; i < HEIGHT * WIDTH; i++) {
        fprintf(f, "%d ", data[i]);
    }

    fclose(f);
}

int main(int argc, char *argv[]) {
    int rank, size;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int rows_per_proc = HEIGHT / size;
    int remainder = HEIGHT % size;

    int my_start, my_rows;

    if (rank < remainder) {
        my_rows = rows_per_proc + 1;
        my_start = rank * my_rows;
    } else {
        my_rows = rows_per_proc;
        my_start = remainder * (rows_per_proc + 1) +
                   (rank - remainder) * rows_per_proc;
    }

    int *local_data = malloc(my_rows * WIDTH * sizeof(int));

    double start = MPI_Wtime();

    for (int i = 0; i < my_rows; i++) {
        int global_i = my_start + i;
        for (int j = 0; j < WIDTH; j++) {
            struct complex c;
            c.real = (j - WIDTH / 2.0) * 4.0 / WIDTH;
            c.imag = (global_i - HEIGHT / 2.0) * 4.0 / HEIGHT;
            local_data[i * WIDTH + j] = cal_pixel(c);
        }
    }

    int *global_image = NULL;
    int *recvcounts = NULL;
    int *displs = NULL;

    if (rank == 0) {
        global_image = malloc(HEIGHT * WIDTH * sizeof(int));
        recvcounts = malloc(size * sizeof(int));
        displs = malloc(size * sizeof(int));

        int offset = 0;
        for (int p = 0; p < size; p++) {
            int count = (p < remainder)
                        ? (rows_per_proc + 1) * WIDTH
                        : rows_per_proc * WIDTH;

            recvcounts[p] = count;
            displs[p] = offset;
            offset += count;
        }
    }

    MPI_Gatherv(local_data, my_rows * WIDTH, MPI_INT,
                global_image, recvcounts, displs, MPI_INT,
                0, MPI_COMM_WORLD);

    double end = MPI_Wtime();

    if (rank == 0) {
        save_pgm("mandelbrot_static.pgm", global_image);
        printf("Static scheduling time: %f seconds\n", end - start);
    }

    free(local_data);
    if (rank == 0) {
        free(global_image);
        free(recvcounts);
        free(displs);
    }

    MPI_Finalize();
    return 0;
}

