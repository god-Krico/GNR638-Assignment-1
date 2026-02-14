#include <pybind11/pybind11.h>

int add_ints(int a, int b) { return a + b; }

PYBIND11_MODULE(gnr638_backend, m) {
  m.def("add_ints", &add_ints, "Add two integers");
}
