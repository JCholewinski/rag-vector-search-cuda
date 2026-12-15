#pragma once

#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Proste argumenty wiersza poleceń w postaci --nazwa wartość (lub sama flaga --nazwa).
class Args {
public:
    Args(int argc, char** argv) {
        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i];
            if (key.rfind("--", 0) != 0) throw std::runtime_error("Nieznany argument: " + key);
            key = key.substr(2);
            if (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
                kv_[key] = argv[++i];
            } else {
                kv_[key] = "";
            }
        }
    }

    bool has(const std::string& key) const { return kv_.count(key) > 0; }

    std::string get(const std::string& key, const std::string& def = "") const {
        auto it = kv_.find(key);
        return it == kv_.end() ? def : it->second;
    }

    std::string require(const std::string& key) const {
        if (!has(key) || get(key).empty()) throw std::runtime_error("Brak wymaganego argumentu --" + key);
        return get(key);
    }

    int get_int(const std::string& key, int def) const { return has(key) ? std::stoi(get(key)) : def; }

    unsigned long long get_u64(const std::string& key, unsigned long long def) const {
        return has(key) ? std::stoull(get(key)) : def;
    }

    // Lista liczb oddzielonych przecinkami, np. --nprobe 1,2,4,8
    std::vector<int> get_int_list(const std::string& key, const std::vector<int>& def) const {
        if (!has(key)) return def;
        std::vector<int> out;
        std::stringstream ss(get(key));
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) out.push_back(std::stoi(item));
        }
        return out;
    }

private:
    std::map<std::string, std::string> kv_;
};
