#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <stdexcept>
#include <cassert>

template <typename T>
struct Comparator {
    virtual bool operator()(T const &, T const &) const = 0;
    virtual ~Comparator() = default;
};

template <typename T>
struct DefaultComparator final : Comparator<T> {
    bool operator()(T const &lha, T const &rha) const override {
        return lha < rha;
    }
};

struct IntComparator final : Comparator<int> {
    bool operator()(int const &lha, int const &rha) const override {
        return lha < rha;
    }
};

struct IntReverseComparator final : Comparator<int> {
    bool operator()(int const &lha, int const &rha) const override {
        return lha > rha;
    }
};

template <typename T>
class PriorityQueue {
private:
    std::vector<T> data;
    Comparator<T> const *comp;

    void sift_up(size_t idx) {
        while (idx > 0) {
            size_t parent = (idx - 1) / 2;
            if (!(*comp)(data[idx], data[parent])) {
                break;
            }
            std::swap(data[idx], data[parent]);
            idx = parent;
        }
    }

    void sift_down(size_t idx) {
        size_t n = data.size();
        while (2 * idx + 1 < n) {
            size_t left = 2 * idx + 1;
            size_t right = 2 * idx + 2;
            size_t top = left;

            if (right < n && (*comp)(data[right], data[left])) {
                top = right;
            }
            if (!(*comp)(data[top], data[idx])) {
                break;
            }
            std::swap(data[idx], data[top]);
            idx = top;
        }
    }

public:
    PriorityQueue() {
        static DefaultComparator<T> default_cmp;
        comp = &default_cmp;
    }

    explicit PriorityQueue(Comparator<T> const &c) : comp(&c) {}

    void push(T const &value) {
        data.push_back(value);
        sift_up(data.size() - 1);
    }

    T const &peek() const {
        if (is_empty()) {
            throw std::out_of_range("PriorityQueue is empty");
        }
        return data[0];
    }

    void poll() {
        if (is_empty()) {
            throw std::out_of_range("PriorityQueue is empty");
        }
        data[0] = data.back();
        data.pop_back();
        if (!data.empty()) {
            sift_down(0);
        }
    }

    bool is_empty() const {
        return data.empty();
    }

    void free() {
        std::vector<T>().swap(data);
    }
};

struct Order {
    int priority;
    std::string title;
};

struct OrderComparator final : Comparator<Order> {
    bool operator()(Order const &lha, Order const &rha) const override {
        return lha.priority < rha.priority;
    }
};

int main() {
    // Базовая проверка (min-heap по умолчанию)
    PriorityQueue<int> q;
    assert(q.is_empty());

    int nums[] = {8, -1, 4, 8, 0, -1, 2};
    for (int x : nums) {
        q.push(x);
    }
    assert(!q.is_empty());

    int expected_min[] = {-1, -1, 0, 2, 4, 8, 8};
    for (int x : expected_min) {
        assert(q.peek() == x);
        q.poll();
    }
    assert(q.is_empty());

    // Проверка с обратным компаратором (max-heap)
    IntReverseComparator desc;
    PriorityQueue<int> max_q(desc);
    for (int x : {3, 9, 1, 9, 5}) {
        max_q.push(x);
    }
    for (int x : {9, 9, 5, 3, 1}) {
        assert(max_q.peek() == x);
        max_q.poll();
    }
    assert(max_q.is_empty());

    // Проверка вперемешку (push + poll) на большом наборе
    IntComparator asc;
    PriorityQueue<int> mix_q(asc);
    std::vector<int> vals;
    for (int i = 0; i < 200; ++i) {
        int v = (i * 29 + 7) % 61 - 30;
        mix_q.push(v);
        vals.push_back(v);
    }
    std::sort(vals.begin(), vals.end());
    for (int v : vals) {
        assert(mix_q.peek() == v);
        mix_q.poll();
    }
    assert(mix_q.is_empty());

    // Проверка free() и повторного использования
    q.push(15);
    q.push(3);
    q.free();
    assert(q.is_empty());
    q.push(7);
    assert(q.peek() == 7);
    q.free();

    // Проверка на строках
    PriorityQueue<std::string> str_q;
    str_q.push("Moscow");
    str_q.push("Kazan");
    str_q.push("Sochi");
    assert(str_q.peek() == "Kazan");
    str_q.poll();
    assert(str_q.peek() == "Moscow");
    str_q.poll();
    assert(str_q.peek() == "Sochi");
    str_q.poll();
    assert(str_q.is_empty());

    // Проверка на пользовательской структуре
    OrderComparator ord_cmp;
    PriorityQueue<Order> ord_q(ord_cmp);
    ord_q.push({3, "regular"});
    ord_q.push({1, "express"});
    ord_q.push({2, "standard"});
    assert(ord_q.peek().title == "express");
    ord_q.poll();
    assert(ord_q.peek().title == "standard");
    ord_q.poll();
    assert(ord_q.peek().title == "regular");
    ord_q.poll();
    assert(ord_q.is_empty());

    // Проверка исключения на пустой очереди
    bool threw = false;
    try {
        q.peek();
    } catch (std::out_of_range const &) {
        threw = true;
    }
    assert(threw);

    std::cout << "PriorityQueue tests passed\n";
    return 0;
}