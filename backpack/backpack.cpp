#include <chrono>
#include <iostream>
#include <vector>
#include <random>
using namespace std;

struct Chromosome {
    vector<int> genes;
    int value;
    int weight;
};

class GA {
public:
    vector<int> weights;
    vector<int> values;
    int capacity;
    int pop_size;
    int generations;
    double crossover_rate;
    double mutation_rate;
    int tournament_size;
    bool elitism;
    int track_interval;
    vector<pair<int, int>> history;
    mt19937 rng;
    uniform_real_distribution<double> uni01;

    GA(const vector<int>& w, const vector<int>& v, int cap,
        int pop = 200, int gens = 500, double cr = 0.8, double mr = 0.02,
        int tour = 3, bool elit = true, int track_k = 50, unsigned seed = chrono::high_resolution_clock::now().time_since_epoch().count())
        : weights(w), values(v), capacity(cap), pop_size(pop), generations(gens),
        crossover_rate(cr), mutation_rate(mr), tournament_size(tour), elitism(elit),
        track_interval(track_k), rng(seed), uni01(0.0, 1.0) {
    }

    int totalWeight(const vector<int>& chrom) {
        int s = 0;
        for (size_t i = 0; i < chrom.size(); ++i) if (chrom[i]) s += weights[i];
        return s;
    }

    int totalValue(const vector<int>& chrom) {
        int s = 0;
        for (size_t i = 0; i < chrom.size(); ++i) if (chrom[i]) s += values[i];
        return s;
    }

    void evaluate(Chromosome& c) {
        c.weight = totalWeight(c.genes);
        c.value = (c.weight <= capacity) ? totalValue(c.genes) : 0;
    }

    Chromosome randomChromosome() {
        Chromosome c;
        c.genes.resize(weights.size());
        for (size_t i = 0; i < weights.size(); ++i) c.genes[i] = (uni01(rng) < 0.5) ? 1 : 0;
        evaluate(c);
        return c;
    }

    const Chromosome& tournamentSelect(const vector<Chromosome>& pop) {
        uniform_int_distribution<int> idxDist(0, (int)pop.size() - 1);
        int best = idxDist(rng);
        for (int i = 1; i < tournament_size; ++i) {
            int cand = idxDist(rng);
            if (pop[cand].value > pop[best].value) best = cand;
        }
        return pop[best];
    }

    pair<Chromosome, Chromosome> crossover(const Chromosome& a, const Chromosome& b) {
        size_t n = a.genes.size();
        Chromosome c1 = a, c2 = b;
        if (uni01(rng) < crossover_rate) {
            uniform_int_distribution<int> cutDist(1, (int)n - 1);
            int cut = cutDist(rng);
            for (int i = cut; i < (int)n; ++i) {
                c1.genes[i] = b.genes[i];
                c2.genes[i] = a.genes[i];
            }
        }
        evaluate(c1);
        evaluate(c2);
        return { c1, c2 };
    }

    void mutate(Chromosome& c) {
        for (size_t i = 0; i < c.genes.size(); ++i) if (uni01(rng) < mutation_rate) c.genes[i] = 1 - c.genes[i];
        evaluate(c);
    }

    Chromosome run() {
        history.clear();
        vector<Chromosome> population;
        population.reserve(pop_size);
        for (int i = 0; i < pop_size; ++i) population.push_back(randomChromosome());

        Chromosome best = population[0];
        for (auto& c : population) if (c.value > best.value) best = c;

        history.push_back({ 0, best.value });

        for (int gen = 0; gen < generations; ++gen) {
            vector<Chromosome> newPop;
            newPop.reserve(pop_size);
            if (elitism) newPop.push_back(best);
            while ((int)newPop.size() < pop_size) {
                const Chromosome& p1 = tournamentSelect(population);
                const Chromosome& p2 = tournamentSelect(population);
                auto pr = crossover(p1, p2);
                mutate(pr.first);
                if ((int)newPop.size() < pop_size) newPop.push_back(pr.first);
                if ((int)newPop.size() < pop_size) {
                    mutate(pr.second);
                    newPop.push_back(pr.second);
                }
            }
            population.swap(newPop);
            for (auto& c : population) if (c.value > best.value) best = c;
            if ((gen + 1) % track_interval == 0) history.push_back({ gen + 1, best.value });
        }

        if (history.empty() || history.back().first != generations) history.push_back({ generations, best.value });
        return best;
    }

    const vector<pair<int, int>>& getHistory() const {
        return history;
    }
};

Chromosome exactKnapsack(const vector<int>& w, const vector<int>& v, int cap) {
    int n = (int)w.size();
    vector<vector<int>> dp(n + 1, vector<int>(cap + 1, 0));
    for (int i = 1; i <= n; ++i) {
        for (int j = 0; j <= cap; ++j) {
            dp[i][j] = dp[i - 1][j];
            if (j >= w[i - 1]) dp[i][j] = max(dp[i][j], dp[i - 1][j - w[i - 1]] + v[i - 1]);
        }
    }
    vector<int> chosen(n, 0);
    int j = cap;
    for (int i = n; i >= 1; --i) {
        if (dp[i][j] != dp[i - 1][j]) {
            chosen[i - 1] = 1;
            j -= w[i - 1];
        }
    }
    Chromosome res;
    res.genes = chosen;
    res.weight = 0;
    res.value = 0;
    for (int i = 0; i < n; ++i) if (chosen[i]) {
        res.weight += w[i];
        res.value += v[i];
    }
    return res;
}

void printResult(const Chromosome& best) {
    cout << "=== Best found solution ===\n";
    cout << "Chromosome: [";
    for (size_t i = 0; i < best.genes.size(); ++i) {
        cout << best.genes[i];
        if (i + 1 < best.genes.size()) cout << ", ";
    }
    cout << "]\n";
    cout << "Total value: " << best.value << "\n";
    cout << "Total weight: " << best.weight << "\n";
    cout << "Selected indices: [";
    bool first = true;
    for (size_t i = 0; i < best.genes.size(); ++i) if (best.genes[i]) {
        if (!first) cout << ", ";
        cout << i;
        first = false;
    }
    cout << "]\n\n";
}

void printHistory(const vector<pair<int, int>>& history) {
    cout << "Improvement chain (generation:value):\n";
    for (auto& p : history) {
        cout << p.first << ":" << p.second << (&p != &history.back() ? ", " : "\n");
    }
    cout << "\n";
}

void test1() {
    vector<int> w = { 12, 2, 1, 1, 4, 1, 2, 8, 7, 3 };
    vector<int> v = { 4, 2, 2, 1, 10, 2, 1, 6, 7, 3 };
    int cap = 15;
    GA ga(w, v, cap, 150, 40, 0.8, 0.03, 3, true, 5);
    Chromosome best = ga.run();
    cout << "Test 1\n";
    printResult(best);
    printHistory(ga.getHistory());
    Chromosome exact = exactKnapsack(w, v, cap);
    cout << "Exact algorithm result:\n";
    printResult(exact);
}

void test2() {
    vector<int> w = { 5, 7, 10, 3, 6, 4, 9, 8, 2, 11, 1, 13 };
    vector<int> v = { 10, 13, 20, 6, 11, 8, 18, 15, 3, 22, 2, 25 };
    int cap = 30;
    GA ga(w, v, cap, 250, 60, 0.85, 0.02, 4, true, 5);
    Chromosome best = ga.run();
    cout << "Test 2\n";
    printResult(best);
    printHistory(ga.getHistory());
    Chromosome exact = exactKnapsack(w, v, cap);
    cout << "Exact algorithm result:\n";
    printResult(exact);
}

void test3() {
    int n = 30;
    vector<int> w(n), v(n);
    for (int i = 0; i < n; ++i) {
        w[i] = 1 + (i * 7) % 13;
        v[i] = 1 + (i * 11) % 20;
    }
    int cap = 60;
    GA ga(w, v, cap, 300, 100, 0.9, 0.01, 5, true, 10);
    Chromosome best = ga.run();
    cout << "Test 3\n";
    printResult(best);
    printHistory(ga.getHistory());
    Chromosome exact = exactKnapsack(w, v, cap);
    cout << "Exact algorithm result:\n";
    printResult(exact);
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    test1();
    test2();
    test3();
    return 0;
}