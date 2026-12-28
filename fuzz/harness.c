// Runs libFuzzer in a thread of its own, which hands its inputs to `fuzz_next`
// of the program. Blood ends a program that traps with `_exit`, and one that a
// signal stops with `raise`. The linker sends both here (`--wrap`), to save the
// input to $FUZZ_ARTIFACTS first.
#include <fcntl.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int LLVMFuzzerRunDriver(int *argc, char ***argv,
                        int (*run)(const uint8_t *, size_t));
_Noreturn void __real__exit(int status);
int __real_raise(int signal);

static int count;
static char **arguments;
static const uint8_t *input;
static size_t length;
static sem_t given, checked;

// glibc gives constructors the arguments of the program.
__attribute__((constructor)) static void keep(int argc, char **argv) {
  count = argc;
  arguments = argv;
}

static void save(void) {
  const char *directory = getenv("FUZZ_ARTIFACTS");
  if (directory == NULL || input == NULL)
    return;
  char path[4096];
  snprintf(path, sizeof path, "%s/crash-%s-%d", directory,
           getenv("FUZZ_TARGET"), getpid());
  int file = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (file < 0 || write(file, input, length) != (ssize_t)length)
    return;
  close(file);
  dprintf(STDERR_FILENO, "The input is in %s\n", path);
}

_Noreturn void __wrap__exit(int status) {
  save();
  __real__exit(status);
}

int __wrap_raise(int signal) {
  save();
  return __real_raise(signal);
}

// The timer of libFuzzer interrupts a wait.
static void wait_for(sem_t *semaphore) {
  while (sem_wait(semaphore) != 0) {
  }
}

static int hand_over(const uint8_t *data, size_t size) {
  input = data;
  length = size;
  sem_post(&given);
  wait_for(&checked);
  input = NULL;
  return 0;
}

static void *drive(void *unused) {
  (void)unused;
  exit(LLVMFuzzerRunDriver(&count, &arguments, hand_over));
}

// The previous input has passed. Copies the next one to `out` and returns its
// size.
size_t fuzz_next(uint8_t *out, size_t room) {
  static int is_running;
  if (is_running) {
    sem_post(&checked);
  } else {
    is_running = 1;
    pthread_t thread;
    sem_init(&given, 0, 0);
    sem_init(&checked, 0, 0);
    if (pthread_create(&thread, NULL, drive, NULL) != 0)
      abort();
  }
  wait_for(&given);
  size_t size = length < room ? length : room;
  if (size > 0)
    memcpy(out, input, size);
  return size;
}

// A check does not hold for the last input.
_Noreturn void fuzz_fail(const char *why, size_t size) {
  fprintf(stderr, "FAILED: %.*s\n", (int)size, why);
  _exit(1);
}
