#include <iostream>
#include <thread>
#include <omp.h>
#define MAX_WEIGHT 100
#define INF 1000000000
#define PROB_OF_EDGE 0.4

using namespace std;

typedef vector<vector<int>> Matrix;

Matrix generate_matrix_of_distances(const int n) {
    Matrix matrix(n, vector<int>(n, INF));
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (i == j) {
                matrix[i][j] = 0;
            } else {
                if (static_cast<float>(rand() % 100) / 100 < PROB_OF_EDGE) {
                    matrix[i][j] = rand() % MAX_WEIGHT;
                }
            }
        }
    }
    return matrix;
}

void print_matrix(const Matrix& matrix) {
    const unsigned n = matrix.size();
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (matrix[i][j] == INF) {
                cout << "INF ";
            } else {
                cout << matrix[i][j] << " ";
            }
        }
        cout << endl;
    }
}

void task(Matrix& dist, const int k, const int i_from, const int i_to) {
    const unsigned n = dist.size();

    for (int i = i_from; i < i_to; i++) {
        for (int j = 0; j < n; j++) {
            const int new_dist = dist[i][k] + dist[k][j];
            if (dist[i][j] > new_dist) {
                dist[i][j] = new_dist;
            }
        }
    }
}

void task_omp(Matrix& dist, const int k, const int num_of_threads) {
    const unsigned n = dist.size();

    #pragma omp parallel for num_threads(num_of_threads)
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            const int new_dist = dist[i][k] + dist[k][j];
            if (dist[i][j] > new_dist) {
                dist[i][j] = new_dist;
            }
        }
    }
}

void floyd_warshall_seq(Matrix& dist) {
    const int n = static_cast<int>(dist.size());

    for (int k = 0; k < n; k++) {
        task(dist, k, 0, n);
    }
}

void floyd_warshall_par(Matrix& dist, const int num_of_threads) {
    const int n = static_cast<int>(dist.size());

    const int step = n / num_of_threads;
    const int remaining = n % num_of_threads;

    for (int k = 0; k < n; k++) {
        int start = 0;
        vector<thread> threads(num_of_threads);

        for (int i = 0; i < num_of_threads; i++) {
            int end = start + step + (i < remaining ? 1 : 0);
            threads[i] = thread(task, ref(dist), k, start, end);
            start = end;
        }

        for (thread& t : threads) t.join();
    }
}

void floyd_warshall_par_omp(Matrix& dist, const int num_of_threads) {
    const int n = static_cast<int>(dist.size());

    for (int k = 0; k < n; k++) {
        task_omp(dist, k, num_of_threads);
    }
}

bool test(const Matrix& initial, const Matrix& result) {
    const int n = static_cast<int>(result.size());

    for (int i = 0; i < n; i++) {
        if (result[i][i] != 0) {
            cout << "FAILED: invalid diagonal el: " << result[i][i] << endl;
            return false;
        }
    }

    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            if (result[i][j] > initial[i][j]) {
                cout << "FAILED: invalid work of algo" << endl;
                return false;
            }
        }
    }

    for (int k = 0; k < n; k++) {
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                if (result[i][k] != INF && result[k][j] != INF) {
                    if (result[i][j] > result[i][k] + result[k][j]) {
                        cout << "FAILED: triangle inequality at i=" << i << " j=" << j << " k=" << k << endl;
                        return false;
                    }
                }
            }
        }
    }

    return true;
}

int main()
{
    srand(time(0));
    Matrix small(4, vector<int>(4, INF));
    for (int i = 0; i < 4; i++) small[i][i] = 0;
    small[0][1] = 100;
    small[0][3] = 200;
    small[1][2] = 5;
    small[2][3] = 3;
    print_matrix(small);

    cout << "TEST SEQ ALGO:" << endl;
    Matrix small_result = small;
    floyd_warshall_seq(small_result);
    cout << endl;
    print_matrix(small_result);
    Matrix expected(4, vector<int>(4, INF));
    for (int i = 0; i < 4; i++) expected[i][i] = 0;
    expected[0][1] = 100;
    expected[0][2] = 105;
    expected[0][3] = 108;
    expected[1][2] = 5;
    expected[1][3] = 8;
    expected[2][3] = 3;
    cout << endl;
    cout << "Test if result graph is the same as expected: " << (small_result == expected ? "PASSED" : "FAILED") << endl;
    cout << "Test if small graph has all properties correct: " << (test(small, small_result) ? "PASSED" : "FAILED") << endl;
    cout << endl;
    int n = 0;
    cout << "Enter number of vertices: ";
    cin >> n;
    const Matrix initial = generate_matrix_of_distances(n);
    Matrix result = initial;
    floyd_warshall_seq(result);
    cout << "Test if large graph has all properties correct: " << (test(initial, result) ? "PASSED" : "FAILED") << endl;
    cout << endl;
    int sizes[] = { 100, 500, 1000, 1500, 2000, 3000 };
    cout << "n\t\ttime, s" << endl;
    for (int n : sizes) {
        const Matrix matrix = generate_matrix_of_distances(n);
        Matrix result = matrix;

        auto start = chrono::high_resolution_clock::now();
        floyd_warshall_seq(result);
        auto end = chrono::high_resolution_clock::now();
        auto time = chrono::duration_cast<chrono::milliseconds>(end - start).count();

        cout << n << "\t\t" << time / 1000.0 << "s" << endl;
    }
    cout << endl;

    cout << "TEST PAR (thread):" << endl;
    Matrix small_par = small;
    floyd_warshall_par(small_par, 2);
    cout << "Test if result graph is the same as expected (thread): " << (small_par == expected ? "PASSED" : "FAILED") << endl;
    cout << "Test if small graph has all properties correct (thread): " << (test(small, small_par) ? "PASSED" : "FAILED") << endl;
    cout << endl;
    cout << "TEST PAR (OpenMP):" << endl;
    Matrix small_omp = small;
    floyd_warshall_par_omp(small_omp, 2);
    cout << "Test if result graph is the same as expected (OpenMP): " << (small_omp == expected ? "PASSED" : "FAILED") << endl;
    cout << "Test if small graph has all properties correct (OpenMP): " << (test(small, small_omp) ? "PASSED" : "FAILED") << endl;
    cout << endl;
    cout << "Enter number of vertices for parallel test: ";
    int n_par = 0;
    cin >> n_par;
    const Matrix initial_par = generate_matrix_of_distances(n_par);
    Matrix result_par = initial_par;
    floyd_warshall_par(result_par, 2);
    cout << "Test if large graph has all properties correct (thread): " << (test(initial_par, result_par) ? "PASSED" : "FAILED") << endl;
    Matrix result_omp = initial_par;
    floyd_warshall_par_omp(result_omp, 2);
    cout << "Test if large graph has all properties correct (OpenMP): " << (test(initial_par, result_omp) ? "PASSED" : "FAILED") << endl;
    cout << endl;

    int thread_counts[] = { 2, 4, 8, 12 };
    for (int t : thread_counts) {
        cout << t << " threads" << endl;
        cout << "n\t\tthread\t\tOpenMP" << endl;
        for (int s : sizes) {
            const Matrix matrix = generate_matrix_of_distances(s);

            Matrix r_thread = matrix;
            auto start = chrono::high_resolution_clock::now();
            floyd_warshall_par(r_thread, t);
            auto end = chrono::high_resolution_clock::now();
            auto time_thread = chrono::duration_cast<chrono::milliseconds>(end - start).count();

            Matrix r_omp = matrix;
            start = chrono::high_resolution_clock::now();
            floyd_warshall_par_omp(r_omp, t);
            end = chrono::high_resolution_clock::now();
            auto time_omp = chrono::duration_cast<chrono::milliseconds>(end - start).count();

            cout << s << "\t\t" << time_thread / 1000.0 << "s\t\t" << time_omp / 1000.0 << "s" << endl;
        }
        cout << endl;
    }

    return 0;
}
