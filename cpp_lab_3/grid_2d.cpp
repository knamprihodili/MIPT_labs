#include <cassert>
#include <new>
#include <utility>

template <typename T>
class Grid final {
public:
    using value_type = T;
    using size_type = unsigned;

private:
    T* data;
    size_type y_size, x_size;

    void clear() {
        if (!data) return;
        size_type n = y_size * x_size;
        for (size_type i = 0; i < n; ++i) {
            data[i].~T();
        }
        ::operator delete(data);
        data = nullptr;
        y_size = 0;
        x_size = 0;
    }

public:
    Grid(T const &t) : Grid(1, 1, t) {}

    Grid(size_type y_size, size_type x_size)
        : data(nullptr), y_size(y_size), x_size(x_size) {
        size_type n = y_size * x_size;
        if (n > 0) {
            data = static_cast<T*>(::operator new(sizeof(T) * y_size * x_size));
            for (size_type i = 0; i < n; ++i) {
                new (data + i) T();
            }
        }
    }

    Grid(size_type y_size, size_type x_size, T const &t)
        : data(nullptr), y_size(y_size), x_size(x_size) {
        size_type n = y_size * x_size;
        if (n > 0) {
            data = static_cast<T*>(::operator new(sizeof(T) * y_size * x_size));
            for (size_type i = 0; i < n; ++i) {
                new (data + i) T(t);
            }
        }
    }

    Grid(Grid<T> const &other)
        : data(nullptr), y_size(other.y_size), x_size(other.x_size) {
        size_type n = y_size * x_size;
        if (n > 0) {
            data = static_cast<T*>(::operator new(sizeof(T) * y_size * x_size));
            for (size_type i = 0; i < n; ++i) {
                new (data + i) T(other.data[i]);
            }
        }
    }

    Grid<T>& operator=(Grid<T> const &other) {
        if (this == &other) return *this;
        Grid<T> tmp(other);
        std::swap(data, tmp.data);
        std::swap(y_size, tmp.y_size);
        std::swap(x_size, tmp.x_size);
        return *this;
    }

    Grid(Grid<T>&& other) noexcept
        : data(other.data), y_size(other.y_size), x_size(other.x_size) {
        other.data = nullptr;
        other.y_size = 0;
        other.x_size = 0;
    }

    Grid<T>& operator=(Grid<T>&& other) noexcept {
        if (this == &other) return *this;
        clear();
        data = other.data;
        y_size = other.y_size;
        x_size = other.x_size;
        other.data = nullptr;
        other.y_size = 0;
        other.x_size = 0;
        return *this;
    }

    ~Grid() {
        clear();
    }

    T operator()(size_type y_idx, size_type x_idx) const {
        return data[y_idx * x_size + x_idx];
    }

    T& operator()(size_type y_idx, size_type x_idx) {
        return data[y_idx * x_size + x_idx];
    }

    T const* operator[](size_type y_idx) const {
        return data + y_idx * x_size;
    }

    T* operator[](size_type y_idx) {
        return data + y_idx * x_size;
    }

    Grid<T>& operator=(T const &t) {
        for (
            auto it = data, end = data + x_size * y_size;
            it != end; ++it
        ) *it = t;
        return *this;
    }

    size_type get_y_size() const { return y_size; }
    size_type get_x_size() const { return x_size; }
};

struct NoDefault {
    int x;
    NoDefault(int x) : x(x) {}
};

int main() {
    Grid<float> g(3, 2, 0.0f);
    assert(3 == g.get_y_size());
    assert(2 == g.get_x_size());

    using gsize_t = Grid<int>::size_type;

    for (gsize_t y_idx = 0; y_idx != g.get_y_size(); ++y_idx)
        for (gsize_t x_idx = 0; x_idx != g.get_x_size(); ++x_idx)
            assert(0.0f == g[y_idx][x_idx]);

    for (gsize_t y_idx = 0; y_idx != g.get_y_size(); ++y_idx)
        for (gsize_t x_idx = 0; x_idx != g.get_x_size(); ++x_idx)
            g[y_idx][x_idx] = 1.0f;

    for (gsize_t y_idx = 0; y_idx != g.get_y_size(); ++y_idx)
        for (gsize_t x_idx = 0; x_idx != g.get_x_size(); ++x_idx)
            assert(1.0f == g(y_idx, x_idx));

    Grid<float> g_copy(g);
    g_copy[0][0] = 5.0f;
    assert(1.0f == g(0, 0));

    Grid<float> g_moved(std::move(g_copy));
    assert(5.0f == g_moved(0, 0));
    assert(0 == g_copy.get_y_size());

    g_copy = g;
    g_moved = std::move(g_copy);
    assert(1.0f == g_moved(0, 0));

    Grid<float> const cg = g;
    assert(1.0f == cg[2][1]);

    Grid<int> one = 42;
    assert(1 == one.get_y_size() && 1 == one.get_x_size());
    assert(42 == one(0, 0));

    Grid<int> def(2, 2);
    def = 7;
    assert(7 == def[1][1]);

    Grid<NoDefault> nd(2, 3, NoDefault(10));
    Grid<NoDefault> nd2 = nd;
    nd2[1][2] = NoDefault(20);
    assert(10 == nd(1, 2).x);
    assert(20 == nd2(1, 2).x);

    return 0;
}