#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define WIDTH 640
#define HEIGHT 480
#define MAX_ITER 255

#define WORK_TAG 1
#define STOP_TAG 2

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
    MPI_Status status;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size < 2) {
        if (rank == 0)
            printf("Dynamic scheduling requires at least 2 processes.\n");
        MPI_Finalize();
        return 0;
    }

    if (rank == 0) {
        // ---------- MASTER ----------
        int *image = malloc(HEIGHT * WIDTH * sizeof(int));
        int next_row = 0;
        double start = MPI_Wtime();

        // Send initial rows
        for (int p = 1; p < size && next_row < HEIGHT; p++) {
            MPI_Send(&next_row, 1, MPI_INT, p, WORK_TAG, MPI_COMM_WORLD);
            next_row++;
        }

        int buffer[WIDTH];

        // While there are still rows to compute
        while (next_row < HEIGHT) {
            MPI_Recv(buffer, WIDTH, MPI_INT, MPI_ANY_SOURCE,
                     MPI_ANY_TAG, MPI_COMM_WORLD, &status);

            int worker = status.MPI_SOURCE;
            int row = status.MPI_TAG;

            for (int j = 0; j < WIDTH; j++)
                image[row * WIDTH + j] = buffer[j];

            MPI_Send(&next_row, 1, MPI_INT, worker, WORK_TAG, MPI_COMM_WORLD);
            next_row++;
        }

        // Receive remaining rows
        for (int p = 1; p < size; p++) {
            MPI_Recv(buffer, WIDTH, MPI_INT, MPI_ANY_SOURCE,
                     MPI_ANY_TAG, MPI_COMM_WORLD, &status);

            int row = status.MPI_TAG;
            for (int j = 0; j < WIDTH; j++)
                image[row * WIDTH + j] = buffer[j];
        }

        // Send stop signal
        for (int p = 1; p < size; p++) {
            int dummy = 0;
            MPI_Send(&dummy, 1, MPI_INT, p, STOP_TAG, MPI_COMM_WORLD);
        }

        double end = MPI_Wtime();

        save_pgm("mandelbrot_dynamic.pgm", image);
        printf("Dynamic scheduling time: %f seconds\n", end - start);

        free(image);
    }
    else {
        // ---------- WORKER ----------
        int row;

        while (1) {
            MPI_Recv(&row, 1, MPI_INT, 0, MPI_ANY_TAG,
                     MPI_COMM_WORLD, &status);

            if (status.MPI_TAG == STOP_TAG)
                break;

            int buffer[WIDTH];

            for (int j = 0; j < WIDTH; j++) {
                struct complex c;
                c.real = (j - WIDTH / 2.0) * 4.0 / WIDTH;
                c.imag = (row - HEIGHT / 2.0) * 4.0 / HEIGHT;
                buffer[j] = cal_pixel(c);
            }

            MPI_Send(buffer, WIDTH, MPI_INT, 0, row, MPI_COMM_WORLD);
        }
    }

    MPI_Finalize();
    return 0;
}

