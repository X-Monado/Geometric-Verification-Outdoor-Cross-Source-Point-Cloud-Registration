// Match GeoTransformer's float radius search and tie ordering while retaining
// only the columns consumed by KPConv. Each worker reuses a single row buffer.
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include "cpu/radius_neighbors/radius_neighbors_cpu.h"

namespace py = pybind11;
using XYZ = py::array_t<float, py::array::c_style | py::array::forcecast>;

py::array_t<int64_t> neighbors(XYZ query, XYZ support,
                               std::vector<int64_t> q_lengths,
                               std::vector<int64_t> s_lengths,
                               float radius, int limit, int threads) {
    if (query.ndim()!=2 || support.ndim()!=2 || query.shape(1)!=3 || support.shape(1)!=3 ||
        q_lengths.size()!=s_lengths.size() || limit<=0 || threads<1 || threads>32)
        throw std::invalid_argument("Invalid neighborhood arguments");
    auto check = [](const std::vector<int64_t>& lengths, int64_t size) {
        for (auto n : lengths) {
            if (n<=0 || n>size) throw std::invalid_argument("Invalid cloud length");
            size-=n;
        }
        if (size) throw std::invalid_argument("Stack length mismatch");
    };
    check(q_lengths, query.shape(0));
    check(s_lengths, support.shape(0));
    const auto nq=query.shape(0), ns=support.shape(0);
    py::array_t<int64_t> output({nq, static_cast<py::ssize_t>(limit)});
    auto* dest=output.mutable_data();
    const auto* q=query.data();
    const auto* s=support.data();
    int width=0;
    {
        py::gil_scoped_release release;
        int64_t q0=0, s0=0;
        for (size_t batch=0; batch<q_lengths.size(); ++batch) {
            PointCloud cloud;
            cloud.pts.reserve(s_lengths[batch]);
            for (int64_t i=s0; i<s0+s_lengths[batch]; ++i)
                cloud.pts.emplace_back(s[3*i], s[3*i+1], s[3*i+2]);
            my_kd_tree_t tree(3, cloud, nanoflann::KDTreeSingleIndexAdaptorParams(10));
            tree.buildIndex();
            nanoflann::SearchParams params;
            params.sorted=true;
            #pragma omp parallel num_threads(threads) reduction(max:width)
            {
                std::vector<std::pair<size_t,float>> matches;
                #pragma omp for schedule(dynamic,128)
                for (int64_t i=q0; i<q0+q_lengths[batch]; ++i) {
                    tree.radiusSearch(q+3*i, radius*radius, matches, params);
                    const int count=std::min<int>(limit, matches.size());
                    width=std::max(width,count);
                    auto* row=dest+i*limit;
                    for (int j=0;j<count;++j) row[j]=s0+matches[j].first;
                    std::fill(row+count,row+limit,ns);
                }
            }
            q0+=q_lengths[batch];
            s0+=s_lengths[batch];
        }
    }
    // The original op also shortens the matrix when all counts are below limit.
    return output[py::make_tuple(py::ellipsis(),py::slice(0,width,1))].cast<py::array_t<int64_t>>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("neighbors", &neighbors);
}
