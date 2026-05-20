#include <iostream>
#include <vector>
#include <cstdlib>
#include <ctime>
#include <mpi.h>

using namespace std;

// ============================================================
// Генерація масиву випадковими числами від 1 до 200
// ============================================================
void generateArray(vector<int>& arr, int size) {
    srand(42);
    for (int i = 0; i < size; i++)
        arr[i] = rand() % 200 + 1;
}

// ============================================================
// Виведення масиву на екран
// ============================================================
void printArray(const vector<int>& arr, const string& label) {
    cout << label << " (size=" << arr.size() << "): ";
    for (int x : arr)
        cout << x << " ";
    cout << endl;
}

// ============================================================
// Серійна фільтрація (для перевірки коректності)
// ============================================================
vector<int> serialFilter(const vector<int>& arr) {
    vector<int> result;
    for (int x : arr)
        if (x % 2 == 0)
            result.push_back(x);
    return result;
}

// ============================================================
// Паралельна фільтрація локального блоку
// ============================================================
vector<int> parallelFilter(const vector<int>& localBlock) {
    vector<int> result;
    for (int x : localBlock)
        if (x % 2 == 0)
            result.push_back(x);
    return result;
}

// ============================================================
// Перевірка коректності результатів
// ============================================================
void testResult(const vector<int>& globalArray,
    const vector<int>& parallelResult, int rank) {
    if (rank != 0) return;

    vector<int> serialResult = serialFilter(globalArray);

    bool equal = (serialResult.size() == parallelResult.size());
    if (equal) {
        for (size_t i = 0; i < serialResult.size(); i++) {
            if (serialResult[i] != parallelResult[i]) {
                equal = false;
                break;
            }
        }
    }

    if (equal)
        cout << "\n[OK] Serial and parallel results are IDENTICAL." << endl;
    else
        cout << "\n[ERROR] Results do NOT match! Check your code." << endl;
}

// ============================================================
// ГОЛОВНА ФУНКЦІЯ
// ============================================================
int main(int argc, char* argv[]) {

    MPI_Init(&argc, &argv);

    int rank, numProcs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numProcs);

    int arraySize = 0;

    // Введення розміру масиву тільки на процесі 0
    if (rank == 0) {
        cout << "=== Parallel Array Filtering (Even Elements) ===" << endl;
        cout << "Number of processes: " << numProcs << endl;

        do {
            cout << "\nEnter array size (>= " << numProcs << "): ";
            cin >> arraySize;
            if (arraySize < numProcs)
                cout << "Array size must be >= number of processes!" << endl;
        } while (arraySize < numProcs);
    }

    // Передаємо розмір усім процесам
    MPI_Bcast(&arraySize, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Визначаємо розміри блоків (загальний випадок)
    int baseSize = arraySize / numProcs;
    int extra = arraySize % numProcs;

    vector<int> sendCounts(numProcs), displs(numProcs);
    int offset = 0;
    for (int i = 0; i < numProcs; i++) {
        sendCounts[i] = baseSize + (i < extra ? 1 : 0);
        displs[i] = offset;
        offset += sendCounts[i];
    }

    int localSize = sendCounts[rank];
    vector<int> localBlock(localSize);
    vector<int> globalArray;

    // Генерація та виведення масиву на процесі 0
    if (rank == 0) {
        globalArray.resize(arraySize);
        generateArray(globalArray, arraySize);
        printArray(globalArray, "\nInitial array");
    }

    // Замір часу починається тут
    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    // Розподіл масиву між процесами
    MPI_Scatterv(rank == 0 ? globalArray.data() : nullptr,
        sendCounts.data(), displs.data(), MPI_INT,
        localBlock.data(), localSize, MPI_INT,
        0, MPI_COMM_WORLD);

    // Кожен процес фільтрує свій блок
    vector<int> localResult = parallelFilter(localBlock);
    int localCount = (int)localResult.size();

    // Збір кількостей парних від усіх процесів
    vector<int> recvCounts(numProcs);
    MPI_Gather(&localCount, 1, MPI_INT,
        recvCounts.data(), 1, MPI_INT,
        0, MPI_COMM_WORLD);

    // Обчислення зміщень для збору результатів
    vector<int> recvDispls(numProcs, 0);
    int totalCount = 0;
    if (rank == 0) {
        for (int i = 1; i < numProcs; i++)
            recvDispls[i] = recvDispls[i - 1] + recvCounts[i - 1];
        for (int i = 0; i < numProcs; i++)
            totalCount += recvCounts[i];
    }

    // Збір результатів на процесі 0
    vector<int> finalResult;
    if (rank == 0)
        finalResult.resize(totalCount);

    MPI_Gatherv(localResult.data(), localCount, MPI_INT,
        rank == 0 ? finalResult.data() : nullptr,
        recvCounts.data(), recvDispls.data(), MPI_INT,
        0, MPI_COMM_WORLD);

    double end = MPI_Wtime();

    // Виведення результатів
    if (rank == 0) {
        printArray(finalResult, "\nFiltered array (even elements)");
        cout << "Even elements count: " << totalCount << " / " << arraySize << endl;
        cout << "Parallel execution time: " << end - start << " seconds" << endl;

        // Серійний час для порівняння
        double s1 = MPI_Wtime();
        vector<int> ser = serialFilter(globalArray);
        double s2 = MPI_Wtime();
        cout << "Serial execution time:   " << s2 - s1 << " seconds" << endl;
        if ((end - start) > 0)
            cout << "Speedup: " << (s2 - s1) / (end - start) << "x" << endl;
    }

    // Перевірка коректності
    testResult(globalArray, finalResult, rank);

    MPI_Finalize();
    return 0;
}