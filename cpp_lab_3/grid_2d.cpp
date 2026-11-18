#include <iostream>
#include <memory>
#include <utility>
#include <cassert>

template <typename T>
class Grid final {
public:
    using value_type = T;
    using size_type = unsigned;

private:
    std::allocator<T> alloc;
    size_type y_size, x_size;
    T* data;

    std::size_t size() const {
        return static_cast<std::size_t>(y_size) * x_size;
    }

    void swap(Grid& other) {
        std::swap(data, other.data);
        std::swap(y_size, other.y_size);
        std::swap(x_size, other.x_size);
    }

public:
    // сетка 1 x 1
    Grid(const T& t) : Grid(1, 1, t) {}

    // элементы по умолчанию
    Grid(size_type y_size, size_type x_size)
        : y_size(y_size), x_size(x_size),
          data(size() ? alloc.allocate(size()) : nullptr) {
        if (!data) return;
        try {
            std::uninitialized_default_construct_n(data, size());
        } catch (...) {
            alloc.deallocate(data, size());
            throw;
        }
    }

    // копии заданного элемента
    Grid(size_type y_size, size_type x_size, const T& t)
        : y_size(y_size), x_size(x_size),
          data(size() ? alloc.allocate(size()) : nullptr) {
        if (!data) return;
        try {
            std::uninitialized_fill_n(data, size(), t);
        } catch (...) {
            alloc.deallocate(data, size());
            throw;
        }
    }

    // копирование
    Grid(const Grid& other)
        : y_size(other.y_size), x_size(other.x_size),
          data(size() ? alloc.allocate(size()) : nullptr) {
        if (!data) return;
        try {
            std::uninitialized_copy_n(other.data, size(), data);
        } catch (...) {
            alloc.deallocate(data, size());
            throw;
        }
    }

    Grid& operator=(const Grid& other) {
        if (this != &other) {
            Grid temp(other);
            swap(temp);
        }
        return *this;
    }

    // перемещение
    Grid(Grid&& other) noexcept : y_size(0), x_size(0), data(nullptr) {
        swap(other);
    }

    Grid& operator=(Grid&& other) noexcept {
        if (this != &other) {
            Grid temp(std::move(other));
            swap(temp);
        }
        return *this;
    }

    ~Grid() {
        if (data) {
            std::destroy_n(data, size());
            alloc.deallocate(data, size());
        }
    }

    T operator()(size_type y_idx, size_type x_idx) const {
        return data[y_idx * x_size + x_idx];
    }

    T& operator()(size_type y_idx, size_type x_idx) {
        return data[y_idx * x_size + x_idx];
    }

    const T* operator[](size_type y_idx) const { return data + y_idx * x_size; }
    T* operator[](size_type y_idx) { return data + y_idx * x_size; }

    Grid& operator=(const T& t) {
        for (std::size_t i = 0; i < size(); ++i) data[i] = t;
        return *this;
    }

    size_type get_y_size() const { return y_size; }
    size_type get_x_size() const { return x_size; }
};

// тип без конструктора по умолчанию
struct Value {
    int value;
    Value(int value) : value(value) {}
};

int main() {
    Grid<float> g(3, 2, 0.0f);
    assert(g.get_y_size() == 3);
    assert(g.get_x_size() == 2);

    for (unsigned y = 0; y < g.get_y_size(); ++y) {
        for (unsigned x = 0; x < g.get_x_size(); ++x) {
            assert(g[y][x] == 0.0f);
            g[y][x] = 1.0f;
            assert(g(y, x) == 1.0f);
        }
    }

    Grid<float> copy = g;
    copy(0, 0) = 2.0f;
    assert(g(0, 0) == 1.0f);

    Grid<float> moved = std::move(copy);
    assert(moved(0, 0) == 2.0f);
    assert(copy.get_y_size() == 0);
    copy = g;
    moved = std::move(copy);
    assert(moved(0, 0) == 1.0f);
    assert(copy.get_y_size() == 0);

    g = 3.0f;
    const Grid<float> cg = g;
    assert(cg[2][1] == 3.0f);
    assert(cg(0, 0) == 3.0f);

    Grid<int> single = 5;
    assert(single.get_y_size() == 1);
    assert(single.get_x_size() == 1);
    assert(single(0, 0) == 5);

    Grid<int> zeros(2, 3);
    zeros = 0;
    assert(zeros[1][2] == 0);

    Grid<Value> values(2, 3, Value(7));
    Grid<Value> values_copy = values;
    values_copy[0][0] = Value(8);
    assert(values[0][0].value == 7);
    assert(values_copy[0][0].value == 8);

    std::cout << "Tests OK\n";
    return 0;
}
