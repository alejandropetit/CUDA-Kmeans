#include <stdio.h>    // incluye funciones de entrada/salida
#include <stdlib.h>   // incluye manejo de memoria dinámica
#include <math.h>     // incluye funciones matemáticas
#include <float.h>    // incluye límites de tipos de punto flotante
#include <string.h>   // incluye funciones de manejo de cadenas

#define MAX_POINTS 10000000 // máximo número de puntos permitidos

#define WARP_SIZE 32
#define FULL_MASK 0xffffffff

_inline_ _device_
float warpReduceSum(float val) {
    for (int offset = WARP_SIZE/2; offset > 0; offset /= 2)
        val += __shfl_down_sync(FULL_MASK, val, offset);
    return val;
}

_inline_ _device_
int warpReduceSum(int val) {
    for (int offset = WARP_SIZE/2; offset > 0; offset /= 2)
        val += __shfl_down_sync(FULL_MASK, val, offset);
    return val;
}


_global_
void add_centroids_warp(const float *points,
                        const int *labels,
                        float *g_sum,
                        int *g_count,
                        int N, int K)
{
    float local_sum_x[3] = {0}; // suponer max 16 clusters por hilo, adaptar según K
    float local_sum_y[3] = {0};
    int local_count[3] = {0};

    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // Paso 1: cada hilo acumula sus puntos
    for (int i = tid; i < N; i += blockDim.x * gridDim.x) {
        int c = labels[i]; // obtiene etiqueta del punto
        float px = points[2*i];
        float py = points[2*i+1];
        local_sum_x[c] += px;
        local_sum_y[c] += py;
        local_count[c] += 1;
    }

    // Paso 2: reducción warp-level
    for (int c = 0; c < K; c++) {
        float sumx = warpReduceSum(local_sum_x[c]);
        float sumy = warpReduceSum(local_sum_y[c]);
        int   cnt  = warpReduceSum(local_count[c]);

        if (threadIdx.x % WARP_SIZE == 0) { // líder del warp
            atomicAdd(&g_sum[2*c], sumx);
            atomicAdd(&g_sum[2*c+1], sumy);
            atomicAdd(&g_count[c], cnt);
        }
    }
}


// Load points from CSV
int load_csv(const char *filename, float **out_points) // función para cargar CSV
{
    FILE *f = fopen(filename, "r"); // abre el archivo en modo lectura
    if (!f) // verifica si no se pudo abrir el archivo
    {
        printf("Error: cannot open file %s\n", filename);
        return -1; // retorna error
    }

    float points = (float) malloc(MAX_POINTS * 2 * sizeof(float)); // reserva memoria para los puntos
    if (!points) // verifica si malloc falló
    {
        printf("Error allocating memory\n");
        fclose(f);
        return -1;
    }

    int count = 0; // contador de puntos
    float x, y; // variables para leer coordenadas

    while (fscanf(f, "%f,%f", &x, &y) == 2) // lee línea del CSV con dos floats
    {
        if (count >= MAX_POINTS) // verifica si se llegó al máximo permitido
            break;

        points[2 * count]     = x; // almacena coordenada X
        points[2 * count + 1] = y; // almacena coordenada Y
        count++; // incrementa contador
    }

    fclose(f); // cierra archivo
    *out_points = points; // asigna puntero de salida
    return count; // retorna número de puntos cargados
}

// Kernel 1: Assign clusters
_global_
void assign_clusters_gpu(const float *points,
                         const float *centroids,
                         int *labels,
                         int N, int K) // kernel para asignar puntos a clusters
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += blockDim.x * gridDim.x)
    {
        float px = points[2 * i]; // carga coordenada X del punto
        float py = points[2 * i + 1]; // carga coordenada Y del punto

        float best_dist = FLT_MAX; // inicializa mejor distancia como máximo posible
        int best_c = -1; // inicializa mejor cluster

        for (int c = 0; c < K; c++) // recorre todos los centroides
        {
            float cx = centroids[2 * c]; // carga X del centroide
            float cy = centroids[2 * c + 1]; // carga Y del centroide

            float dx = px - cx; // diferencia en X
            float dy = py - cy; // diferencia en Y
            float d = dx * dx + dy * dy; // distancia cuadrática

            if (d < best_dist) // verifica si distancia es mejor
            {
                best_dist = d;
                best_c = c;
            }
        }
        labels[i] = best_c; // asigna etiqueta del cluster al punto
    }
}

// Kernel 2: Sum cluster contributions
_global_
void add_centroids(const float *points,
                   const int *labels,
                   float *g_sum,
                   int *g_count,
                   int N, int K) // kernel para acumular sumas parciales por cluster
{
    extern _shared_ float sdata[]; // declara memoria compartida dinámica

    float *s_sum   = sdata; // puntero a región de sumas en shared memory
    int   s_count = (int)&s_sum[2 * K]; // puntero a región de contadores en shared memory

    int tid = threadIdx.x; // id del hilo dentro del bloque

    for (int c = tid; c < 2 * K; c += blockDim.x) // inicializa sumas en memoria compartida
        s_sum[c] = 0.0f;

    for (int c = tid; c < K; c += blockDim.x) // inicializa contadores en memoria compartida
        s_count[c] = 0;

    __syncthreads(); // sincroniza hilos del bloque

    for (int i = blockIdx.x * blockDim.x + tid; i < N; i += blockDim.x * gridDim.x)
    {
        // i inicial: índice global del hilo
        // condición: i < N → mientras queden puntos
        // incremento: i += blockDim.x*gridDim.x → siguiente punto que toca procesar a este hilo

        int c = labels[i]; // obtiene etiqueta del punto

        float px = points[2 * i]; // coordenada X
        float py = points[2 * i + 1]; // coordenada Y

        atomicAdd(&s_sum[2 * c], px); // suma X al cluster
        atomicAdd(&s_sum[2 * c + 1], py); // suma Y al cluster
        atomicAdd(&s_count[c], 1); // incrementa contador del cluster
    }

    __syncthreads(); // sincroniza hilos antes de mover a global

    if (tid < K) // solo algunos hilos envían resultados a memoria global
    {
        atomicAdd(&g_sum[2 * tid],     s_sum[2 * tid]); // mueve suma de X
        atomicAdd(&g_sum[2 * tid + 1], s_sum[2 * tid + 1]); // mueve suma de Y
        atomicAdd(&g_count[tid],       s_count[tid]); // mueve contador
    }
}

// Update centroids
float update_centroids_gpu(
    const float *d_points,
    float *d_centroids,
    const int *d_labels,
    int N, int K) // función para actualizar centroides
{
    float *d_sum   = NULL; // puntero a sumas en device
    int   *d_count = NULL; // puntero a contadores en device

    cudaMalloc(&d_sum,   sizeof(float) * 2 * K); // reserva memoria en device para sumas
    cudaMalloc(&d_count, sizeof(int)   * K); // reserva memoria en device para contadores
    cudaMemset(d_sum,   0, sizeof(float) * 2 * K); // inicializa sumas a cero
    cudaMemset(d_count, 0, sizeof(int)   * K); // inicializa contadores a cero

    int block_size = 256; // tamaño del bloque
    int grid_size  = (N + block_size - 1) / block_size; // número de bloques

    //size_t shmem = sizeof(float) * 2 * K + sizeof(int) * K; // tamaño de memoria compartida

    add_centroids_warp<<<grid_size, block_size>>>(d_points, d_labels, d_sum, d_count, N, K);

    cudaDeviceSynchronize(); // espera que kernel termine

    float h_sum       = (float) malloc(sizeof(float) * 2 * K); // reserva sumas en host
    int   h_count     = (int)   malloc(sizeof(int)   * K); // reserva contadores en host
    float h_centroids = (float) malloc(sizeof(float) * 2 * K); // reserva centroides en host

    cudaMemcpy(h_centroids, d_centroids, sizeof(float) * 2 * K, cudaMemcpyDeviceToHost); // copia centroides del device al host
    cudaMemcpy(h_sum,       d_sum,       sizeof(float) * 2 * K, cudaMemcpyDeviceToHost); // copia sumas
    cudaMemcpy(h_count,     d_count,     sizeof(int)   * K,     cudaMemcpyDeviceToHost); // copia contadores

    float movement = 0.0f; // variable para almacenar desplazamiento total

    for (int c = 0; c < K; c++) // recorre clusters para recalcular centroide
    {
        float oldx = h_centroids[2 * c]; // X anterior
        float oldy = h_centroids[2 * c + 1]; // Y anterior

        float newx = oldx; // inicializa nuevo X
        float newy = oldy; // inicializa nuevo Y

        if (h_count[c] > 0) // verifica si cluster tiene puntos
        {
            newx = h_sum[2 * c]     / h_count[c]; // recalcula X
            newy = h_sum[2 * c + 1] / h_count[c]; // recalcula Y
        }

        float dx = newx - oldx; // diferencia en X
        float dy = newy - oldy; // diferencia en Y
        movement += dx * dx + dy * dy; // acumula desplazamiento

        h_centroids[2 * c]     = newx; // actualiza X
        h_centroids[2 * c + 1] = newy; // actualiza Y
    }

    cudaMemcpy(d_centroids, h_centroids, sizeof(float) * 2 * K, cudaMemcpyHostToDevice); // copia centroides actualizados al device

    free(h_sum); // libera memoria de sumas
    free(h_count); // libera contadores
    free(h_centroids); // libera centroides
    cudaFree(d_sum); // libera device sum
    cudaFree(d_count); // libera device count

    return movement; // retorna desplazamiento total
}

// Main K-Means loop on GPU
void kmeans_gpu(
    float *points,
    float *centroids,
    int N, int K,
    int max_iters,
    float epsilon) // función principal del algoritmo
{
    float *d_points    = NULL; // puntero puntos en device
    float *d_centroids = NULL; // puntero centroides en device
    int   *d_labels    = NULL; // puntero labels en device

    cudaMalloc(&d_points,    N * 2 * sizeof(float)); // reserva memoria device para puntos
    cudaMalloc(&d_centroids, K * 2 * sizeof(float)); // reserva memoria device para centroides
    cudaMalloc(&d_labels,    N * sizeof(int)); // reserva memoria device para labels

    cudaMemcpy(d_points,    points,    N * 2 * sizeof(float), cudaMemcpyHostToDevice); // copia puntos a device
    cudaMemcpy(d_centroids, centroids, K * 2 * sizeof(float), cudaMemcpyHostToDevice); // copia centroides a device

    int block_size = 256; // tamaño del bloque
    int grid_size  = (N + block_size - 1) / block_size; // número de bloques

    // CUDA EVENTS
    cudaEvent_t start_all, stop_all; // declara eventos para tiempo total
    cudaEventCreate(&start_all); // crea evento inicio
    cudaEventCreate(&stop_all); // crea evento fin

    cudaEventRecord(start_all); // marca inicio de todo el algoritmo

    for (int it = 0; it < max_iters; it++) // bucle principal de iteraciones
    {
        cudaEvent_t t0, t1; // crea eventos por iteración
        cudaEventCreate(&t0); // evento inicio iteración
        cudaEventCreate(&t1); // evento fin iteración

        cudaEventRecord(t0); // comienza a medir iteración

        assign_clusters_gpu<<<grid_size, block_size>>>( // ejecuta kernel asignación
            d_points, d_centroids, d_labels, N, K);
        cudaDeviceSynchronize(); // espera a que termine

        float movement = update_centroids_gpu( // actualiza centroides
            d_points, d_centroids, d_labels, N, K);

        cudaEventRecord(t1); // marca fin iteración
        cudaEventSynchronize(t1); // sincroniza

        float ms_it = 0; // variable para ms de iteración
        cudaEventElapsedTime(&ms_it, t0, t1); // calcula tiempo transcurrido

        printf("iteration %d - centroid movement = %.6f - iterTime(ms)=%.4f\n",
               it, movement, ms_it); // imprime datos de la iteración

        cudaEventDestroy(t0); // destruye evento inicio
        cudaEventDestroy(t1); // destruye evento fin

        if (movement < epsilon) // condición de convergencia
        {
            printf("converged after %d iterations.\n", it);
            break; // termina bucle
        }
    }

    cudaEventRecord(stop_all); // marca fin total
    cudaEventSynchronize(stop_all); // sincroniza

    float total_ms = 0; // variable tiempo total
    cudaEventElapsedTime(&total_ms, start_all, stop_all); // calcula tiempo total

    printf("Total execution time (ms): %.4f\n", total_ms); // imprime tiempo total

    cudaEventDestroy(start_all); // destruye evento inicio total
    cudaEventDestroy(stop_all); // destruye evento fin total

    cudaMemcpy(centroids, d_centroids, sizeof(float) * 2 * K, cudaMemcpyDeviceToHost); // copia centroides finales al host

    cudaFree(d_points); // libera memoria de puntos
    cudaFree(d_centroids); // libera centroides
    cudaFree(d_labels); // libera etiquetas
}

// Main
int main(int argc, char **argv) // función principal del programa
{
    if (argc < 2) // verifica si no se pasó archivo CSV
    {
        printf("Usage: %s data.csv\n", argv[0]); // imprime uso correcto
        return 1; // terminar programa
    }

    float *points = NULL; // puntero a puntos
    int N = load_csv(argv[1], &points); // carga puntos desde CSV
    if (N <= 0) // verifica si hubo error
        return 1; // termina programa

    int K = 3; // número de clusters
    float centroids[6] = {0,4, 3,1, 8,11}; // centroides iniciales

    printf("Loaded %d points.\n", N);

    int max_iters = 100; // máximo de iteraciones
    float ep = 1e-4f; // epsilon de convergencia

    kmeans_gpu(points, centroids, N, K, max_iters, ep); // ejecuta K-Means en GPU

    printf("\nFinal centroids:\n");
    for (int c = 0; c < K; c++) // recorre centroides
    {
        printf("C%d = (%f, %f)\n", c, centroids[2 * c], centroids[2 * c + 1]); // imprime coordenadas
    }

    free(points); // libera memoria de puntos
    return 0; // termina programa correctamente
}