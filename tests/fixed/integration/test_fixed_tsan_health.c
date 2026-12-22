#include <pthread.h>
#include <stdio.h>
#include <string.h>

static int value;
static pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;

static void *worker(void *arg) {
    for (int i = 0; i < 10000; ++i) {
        if (arg && pthread_mutex_lock(&mutex)) return &value;
        ++value;
        if (arg && pthread_mutex_unlock(&mutex)) return &value;
    }
    return NULL;
}

int main(int argc, char **argv) {
    if (argc != 2 || (strcmp(argv[1], "race") && strcmp(argv[1], "mutex"))) return 2;
    pthread_t a, b;
    void *mode = strcmp(argv[1], "mutex") == 0 ? &value : NULL;
    void *a_result, *b_result;
    if (pthread_create(&a, NULL, worker, mode) || pthread_create(&b, NULL, worker, mode)) return 3;
    if (pthread_join(a, &a_result) || pthread_join(b, &b_result) || a_result || b_result) return 4;
    printf("HEALTH_COMPLETED value=%d mode=%s\n", value, argv[1]);
    return mode && value != 20000 ? 5 : 0;
}
