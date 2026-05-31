#include <iostream>
#include <vector>
#include <cstdlib>
#include <iomanip>
#include <algorithm>
#include <omp.h>
void bubble_sort_serial(std::vector<int>& arr) {
    int n = arr.size();
    for (int i = 0; i < n - 1; i++)
        for (int j = 0; j < n - i - 1; j++)
            if (arr[j] > arr[j + 1])
                std::swap(arr[j], arr[j + 1]);
}
void bubble_sort_parallel(std::vector<int>& arr, int threads) {
    int n = arr.size();
    for (int phase = 0; phase < n; phase++) {
        int start = phase % 2; // 0 = even phase, 1 = odd phase
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int j = start; j < n - 1; j += 2) {
            if (arr[j] > arr[j + 1])
                std::swap(arr[j], arr[j + 1]);
        }
    }
}
double run_serial(int N) {
    std::vector<int> arr(N);
    srand(42);
    for (int i = 0; i < N; i++) arr[i] = rand() % 10000 + 1;
    double t_start = omp_get_wtime();
    bubble_sort_serial(arr);
    return omp_get_wtime() - t_start;
}
double run_parallel(int N, int threads) {
    std::vector<int> arr(N);
    srand(42);
    for (int i = 0; i < N; i++) arr[i] = rand() % 10000 + 1;
    double t_start = omp_get_wtime();
    bubble_sort_parallel(arr, threads);
    return omp_get_wtime() - t_start;
}
int main() {
    int sizes[] = { 2000, 5000, 10000, 20000, 40000};
    std::cout << "  BENCHMARK: Odd-Even Bubble Sort OpenMP" << std::endl;
    std::cout << "  Max threads: " << omp_get_max_threads() << std::endl;
    std::cout << std::left
        << std::setw(10) << "N"
        << std::setw(12) << "1 thread"
        << std::setw(14) << "2 threads"
        << std::setw(10) << "Speedup"
        << std::setw(14) << "4 threads"
        << std::setw(10) << "Speedup"
        << std::setw(14) << "8 threads"
        << std::setw(10) << "Speedup"
        << std::endl;
    std::cout << std::string(94, '-') << std::endl;
    for (int N : sizes) {
        double t1 = run_serial(N);
        double t2 = run_parallel(N, 2);
        double t4 = run_parallel(N, 4);
        double t8 = run_parallel(N, 8);
        std::cout << std::fixed << std::setprecision(4);
        std::cout << std::left
            << std::setw(10) << N
            << std::setw(12) << t1
            << std::setw(14) << t2
            << std::setw(10) << (t1 / t2)
            << std::setw(14) << t4
            << std::setw(10) << (t1 / t4)
            << std::setw(14) << t8
            << std::setw(10) << (t1 / t8)
            << std::endl;
    }
    return 0;
} 