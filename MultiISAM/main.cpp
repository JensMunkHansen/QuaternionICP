// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) Jens Munk Hansen

// Standard C++ headers
#include <iostream>

// GTSAM headers
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/nonlinear/ISAM2.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/slam/BetweenFactor.h>

// Internal headers
#include <ICP/CommonOptions.h>
#include <ICP/Grid.h>
#include <ICP/GridLoader.h>
#include <ICP/SE3.h>

using namespace ICP;
using gtsam::symbol_shorthand::X;

namespace
{

/// Convert Pose7 [qx, qy, qz, qw, tx, ty, tz] to gtsam::Pose3
gtsam::Pose3 toPose3(const Pose7& p)
{
    // Rot3::Quaternion is scalar-first (w, x, y, z)
    return gtsam::Pose3(gtsam::Rot3::Quaternion(p[3], p[0], p[1], p[2]),
                        gtsam::Point3(p[4], p[5], p[6]));
}

/// Convert gtsam::Pose3 back to Pose7 [qx, qy, qz, qw, tx, ty, tz]
Pose7 toPose7(const gtsam::Pose3& T)
{
    const auto q = T.rotation().toQuaternion();
    Pose7 p;
    p << q.x(), q.y(), q.z(), q.w(), T.x(), T.y(), T.z();
    return p;
}

} // namespace

int main(int argc, char** argv)
{
    CommonOptions opts;
    if (!parseArgs(argc, argv, opts, "MultiISAM - Multi-view registration with iSAM2"))
    {
        return 1;
    }

    if (opts.gridFolder.empty())
    {
        std::cerr << "Error: MultiISAM requires a grid folder (multi-grid mode)\n";
        return 1;
    }

    std::cout << "Loading grids from: " << opts.gridFolder << "\n";
    std::vector<Grid> grids = loadGrids(opts.gridFolder, opts.gridIndices);
    if (grids.size() < 2)
    {
        std::cerr << "Error: Need at least 2 grids\n";
        return 1;
    }
    std::cout << "Loaded " << grids.size() << " grids\n";

    // ------------------------------------------------------------------
    // Stage 0 scaffold: insert all grid poses into an ISAM2 instance.
    //
    // Gauge freedom is fixed by a tight prior on the first grid; the
    // remaining poses get loose priors so the system is fully constrained
    // until ICP-derived between-factors (point-to-plane edges from
    // buildEdges/GridSearch correspondences) replace them.
    // ------------------------------------------------------------------
    gtsam::ISAM2Params params;
    params.relinearizeThreshold = 0.01;
    params.relinearizeSkip = 1;
    gtsam::ISAM2 isam(params);

    gtsam::NonlinearFactorGraph graph;
    gtsam::Values initial;

    const auto tightPrior = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << 1e-6, 1e-6, 1e-6, 1e-8, 1e-8, 1e-8).finished());
    const auto loosePrior = gtsam::noiseModel::Diagonal::Sigmas(
        (gtsam::Vector(6) << 1.0, 1.0, 1.0, 10.0, 10.0, 10.0).finished());

    for (size_t i = 0; i < grids.size(); i++)
    {
        const gtsam::Pose3 pose = toPose3(grids[i].pose);
        initial.insert(X(i), pose);
        graph.addPrior(X(i), pose, (i == 0) ? tightPrior : loosePrior);
    }

    isam.update(graph, initial);
    const gtsam::Values estimate = isam.calculateEstimate();

    std::cout << "\niSAM2 update complete (" << estimate.size() << " poses)\n";
    for (size_t i = 0; i < grids.size(); i++)
    {
        const Pose7 p = toPose7(estimate.at<gtsam::Pose3>(X(i)));
        std::cout << "  Grid " << i << ": " << poseToString(p) << "\n";
    }

    return 0;
}
