// Body-fitted, two-dimensional scalar H_z Maxwell FEM, exp(-i omega t).
// Q1/Q2 elements, exact analytic curved coordinates, Fourier-Galerkin circular DtN.
// Eigen supplies a pivoted sparse LU factorization. See README.md for the weak form.
#include <Eigen/Sparse>
#include <Eigen/SparseLU>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using C = std::complex<double>;
using Mat = Eigen::MatrixXcd;
using Sparse = Eigen::SparseMatrix<C>;
using Triplet = Eigen::Triplet<C>;
constexpr C I(0, 1);
const double pi = std::acos(-1.0);

bool finite(C z) { return std::isfinite(z.real()) && std::isfinite(z.imag()); }
C read_complex() {
    double a, b;
    if (!(std::cin >> a >> b) || !std::isfinite(a) || !std::isfinite(b))
        throw std::runtime_error("Invalid complex input");
    return C(a, b);
}
void shape(int p, double x, double* n, double* dn) {
    if (p == 1) {
        n[0] = (1-x)/2; n[1] = (1+x)/2;
        dn[0] = -.5; dn[1] = .5;
    } else {
        n[0] = x*(x-1)/2; n[1] = 1-x*x; n[2] = x*(x+1)/2;
        dn[0] = x-.5; dn[1] = -2*x; dn[2] = x+.5;
    }
}
void gauss(int n, std::vector<double>& points, std::vector<double>& weights) {
    points.resize(n); weights.resize(n);
    for (int j = 0; j < (n+1)/2; ++j) {
        double z = std::cos(pi*(j+.75)/(n+.5)), derivative = 0;
        for (int it = 0; it < 50; ++it) {
            double p0 = 1, p1 = z;
            for (int k = 2; k <= n; ++k) {
                double p2 = ((2*k-1)*z*p1-(k-1)*p0)/k;
                p0 = p1; p1 = p2;
            }
            derivative = n*(z*p1-p0)/(z*z-1);
            double step = p1/derivative;
            z -= step;
            if (std::abs(step) < 2e-15) break;
        }
        points[j] = -z; points[n-1-j] = z;
        weights[j] = weights[n-1-j] = 2/((1-z*z)*derivative*derivative);
    }
}
struct Region { C er, ep; int elements; double grading; };
struct Ring { double lo, hi, alo, ahi; int region; };
struct Geometry {
    double radius, rx, ry, ty, jacobian;
};
Geometry geometry(const Ring& ring, double x, double y, double theta0,
                  double dtheta, int symmetry, double angle) {
    double t=(x+1)/2, theta=theta0+(y+1)*dtheta/2;
    double c=std::cos(symmetry*(theta-angle)), s=std::sin(symmetry*(theta-angle));
    double lo=ring.lo+ring.alo*c, hi=ring.hi+ring.ahi*c;
    double r=lo+t*(hi-lo), rx=(hi-lo)/2, ty=dtheta/2;
    double ry=-symmetry*(ring.alo+t*(ring.ahi-ring.alo))*s*ty;
    if (!(r > 0 && rx > 0)) throw std::runtime_error("Nonpositive mapped element Jacobian");
    return {r, rx, ry, ty, r*rx*ty};
}
void write_c(C z) {
    if (!finite(z)) throw std::runtime_error("Nonfinite output");
    std::cout << '[' << z.real() << ',' << z.imag() << ']';
}
void write_matrix(const Mat& a) {
    std::cout << '[';
    for (int i=0; i<a.rows(); ++i) {
        if (i) std::cout << ',';
        std::cout << '[';
        for (int j=0; j<a.cols(); ++j) {
            if (j) std::cout << ',';
            write_c(a(i,j));
        }
        std::cout << ']';
    }
    std::cout << ']';
}
int main() {
    try {
        Eigen::setNbThreads(1);
        const auto start=std::chrono::steady_clock::now();
        int p, nt, nr, rhs_count, cutoff, nq, symmetry;
        double k0, angle;
        std::string version;
        if (!(std::cin >> version >> p >> nt >> nr >> rhs_count >> cutoff >> nq
                       >> k0 >> symmetry >> angle) || version != "annular-fem-v1"
            || (p != 1 && p != 2) || nt < 4 || nr < 1 || nr > 2000
            || rhs_count < 1 || rhs_count > 64 || cutoff < 0 || cutoff > 4096
            || nq < 3 || nq > 32 || !std::isfinite(k0) || k0 <= 0
            || symmetry < 0 || symmetry > 128 || !std::isfinite(angle))
            throw std::runtime_error("Invalid FEM protocol header");
        int na=p*nt, nm=2*cutoff+1;
        if (na > 1024) throw std::runtime_error("Angular node cap is 1024");
        std::vector<double> bounds(nr+1), amplitudes(nr+1);
        for (int j=0; j<=nr; ++j) {
            if (!(std::cin >> bounds[j] >> amplitudes[j])
                || !std::isfinite(bounds[j]) || !std::isfinite(amplitudes[j])
                || bounds[j] <= std::abs(amplitudes[j]))
                throw std::runtime_error("Invalid interface radius/amplitude");
            if (j && bounds[j]-bounds[j-1] <= std::abs(amplitudes[j]-amplitudes[j-1]))
                throw std::runtime_error("Crossing interfaces");
        }
        if (amplitudes.front() != 0 || amplitudes.back() != 0)
            throw std::runtime_error("Both DtN boundaries must be circles");
        std::vector<Region> regions(nr);
        std::vector<Ring> rings;
        for (int j=0; j<nr; ++j) {
            Region& region=regions[j];
            region.er=read_complex(); region.ep=read_complex();
            if (!(std::cin >> region.elements >> region.grading) || region.elements < 1
                || region.elements > 10000 || !std::isfinite(region.grading)
                || std::abs(region.grading) > .8 || region.er == C(0)
                || region.ep == C(0) || region.er.imag()<0 || region.ep.imag()<0)
                throw std::runtime_error("Invalid passive material or radial mesh");
            auto fraction=[&](int q) {
                double u=double(q)/region.elements;
                return u+region.grading*(u*u-u);
            };
            for (int q=0; q<region.elements; ++q) {
                double s0=fraction(q), s1=fraction(q+1);
                rings.push_back({bounds[j]+s0*(bounds[j+1]-bounds[j]),
                                 bounds[j]+s1*(bounds[j+1]-bounds[j]),
                                 amplitudes[j]+s0*(amplitudes[j+1]-amplitudes[j]),
                                 amplitudes[j]+s1*(amplitudes[j+1]-amplitudes[j]),j});
            }
        }
        if (regions.front().er != C(1) || regions.front().ep != C(1)
            || regions.back().er != C(1) || regions.back().ep != C(1))
            throw std::runtime_error("DtN boundaries require vacuum buffer regions");
        int ne=static_cast<int>(rings.size()), nodes=(p*ne+1)*na;
        if (nodes > 200000) throw std::runtime_error("Total node cap is 200000");
        Eigen::VectorXcd tin(nm), tout(nm);
        Mat forcing(nm,rhs_count);
        for (int m=0; m<nm; ++m) {
            tin[m]=read_complex(); tout[m]=read_complex();
            if (tin[m].imag()!=0 || tout[m].imag()<0)
                throw std::runtime_error("Invalid regular/outgoing vacuum DtN symbol");
            for (int j=0; j<rhs_count; ++j) forcing(m,j)=read_complex();
        }
        std::string trailing;
        if (std::cin >> trailing) throw std::runtime_error("Unexpected trailing input");
        std::vector<double> qp,qw;
        gauss(nq,qp,qw);
        const double dtheta=2*pi/nt;
        std::vector<Triplet> entries;
        entries.reserve(ne*nt*(p+1)*(p+1)*(p+1)*(p+1)+2*na*na);
        Mat rhs=Mat::Zero(nodes,rhs_count);
        int nn=(p+1)*(p+1);
        auto local_nodes=[&](int ring,int sector,int* ids) {
            for (int a=0; a<=p; ++a)
                for (int b=0; b<=p; ++b)
                    ids[a*(p+1)+b]=(p*ring+a)*na+(p*sector+b)%na;
        };
        for (int ie=0; ie<ne; ++ie) for (int it=0; it<nt; ++it) {
            int ids[9]; local_nodes(ie,it,ids);
            const Region& reg=regions[rings[ie].region];
            C local[81]{};
            for (int iq=0; iq<nq; ++iq) for (int jq=0; jq<nq; ++jq) {
                double nx[3],dx[3],ny[3],dy[3],nv[9],gr[9],gt[9];
                shape(p,qp[iq],nx,dx); shape(p,qp[jq],ny,dy);
                Geometry g=geometry(rings[ie],qp[iq],qp[jq],it*dtheta,dtheta,symmetry,angle);
                for (int a=0; a<=p; ++a) for (int b=0; b<=p; ++b) {
                    int j=a*(p+1)+b;
                    nv[j]=nx[a]*ny[b]; gr[j]=dx[a]*ny[b]/g.rx;
                    gt[j]=(nx[a]*dy[b]-g.ry*gr[j])/(g.radius*g.ty);
                }
                double weight=qw[iq]*qw[jq]*g.jacobian;
                for (int a=0; a<nn; ++a) for (int b=0; b<nn; ++b)
                    local[a*nn+b]+=weight*(gr[a]*gr[b]/reg.ep+gt[a]*gt[b]/reg.er-k0*k0*nv[a]*nv[b]);
            }
            for (int a=0; a<nn; ++a) for (int b=0; b<nn; ++b)
                entries.emplace_back(ids[a],ids[b],local[a*nn+b]);
        }
        // V maps nodal traces to their true FE Fourier coefficients by integration.
        Mat V=Mat::Zero(nm,na);
        for (int it=0; it<nt; ++it) for (int q=0; q<nq; ++q) {
            double n[3],dn[3]; shape(p,qp[q],n,dn);
            double theta=(it+(qp[q]+1)/2)*dtheta, weight=qw[q]*dtheta/(4*pi);
            for (int m=-cutoff; m<=cutoff; ++m) {
                C phase=std::exp(-I*double(m)*theta)*weight;
                for (int b=0; b<=p; ++b) V(m+cutoff,(p*it+b)%na)+=phase*n[b];
            }
        }
        Mat bin=2*pi*bounds.front()*(V.adjoint()*tin.asDiagonal()*V);
        Mat bout=-2*pi*bounds.back()*(V.adjoint()*tout.asDiagonal()*V);
        rhs.topRows(na)=-2*pi*bounds.front()*(V.adjoint()*forcing);
        for (int a=0; a<na; ++a) for (int b=0; b<na; ++b) {
            entries.emplace_back(a,b,bin(a,b));
            entries.emplace_back(nodes-na+a,nodes-na+b,bout(a,b));
        }
        Sparse matrix(nodes,nodes);
        matrix.setFromTriplets(entries.begin(),entries.end()); matrix.makeCompressed();
        const auto assembled=std::chrono::steady_clock::now();
        Eigen::SparseLU<Sparse,Eigen::COLAMDOrdering<int>> factor;
        factor.analyzePattern(matrix); factor.factorize(matrix);
        if (factor.info()!=Eigen::Success) throw std::runtime_error("Sparse LU factorization failed");
        Mat solution=factor.solve(rhs);
        if (factor.info()!=Eigen::Success || !solution.allFinite())
            throw std::runtime_error("Sparse LU solve failed");
        const auto solved=std::chrono::steady_clock::now();
        Mat residual=matrix*solution-rhs;
        Mat inner=V*solution.topRows(na), outer=V*solution.bottomRows(na);
        Eigen::MatrixXd absorption=Eigen::MatrixXd::Zero(nr,rhs_count);
        for (int ie=0; ie<ne; ++ie) for (int it=0; it<nt; ++it) {
            int ids[9]; local_nodes(ie,it,ids);
            const Region& reg=regions[rings[ie].region];
            if (reg.er.imag()==0 && reg.ep.imag()==0) continue;
            for (int iq=0; iq<nq; ++iq) for (int jq=0; jq<nq; ++jq) {
                double nx[3],dx[3],ny[3],dy[3];
                shape(p,qp[iq],nx,dx); shape(p,qp[jq],ny,dy);
                Geometry g=geometry(rings[ie],qp[iq],qp[jq],it*dtheta,dtheta,symmetry,angle);
                for (int col=0; col<rhs_count; ++col) {
                    C hr=0,ht=0;
                    for (int a=0; a<=p; ++a) for (int b=0; b<=p; ++b) {
                        C h=solution(ids[a*(p+1)+b],col);
                        double gr=dx[a]*ny[b]/g.rx;
                        hr+=h*gr; ht+=h*(nx[a]*dy[b]-g.ry*gr)/(g.radius*g.ty);
                    }
                    C er=I*ht/(k0*reg.er), ep=-I*hr/(k0*reg.ep);
                    absorption(rings[ie].region,col)+=k0/2*qw[iq]*qw[jq]*g.jacobian
                        *(reg.er.imag()*std::norm(er)+reg.ep.imag()*std::norm(ep));
                }
            }
        }
        std::cout << std::setprecision(17) << "{\"schema\":\"annular-fem-v1\",\"nodes\":" << nodes
                  << ",\"elements\":" << ne*nt << ",\"nonzeros\":" << matrix.nonZeros()
                  << ",\"assembly_seconds\":" << std::chrono::duration<double>(assembled-start).count()
                  << ",\"solve_seconds\":" << std::chrono::duration<double>(solved-assembled).count();
        std::cout << ",\"relative_residual\":[";
        for (int j=0; j<rhs_count; ++j) {
            if (j) std::cout << ',';
            std::cout << residual.col(j).norm()/std::max(rhs.col(j).norm(),1e-300);
        }
        std::cout << "],\"inner_coefficients\":"; write_matrix(inner);
        std::cout << ",\"outer_coefficients\":"; write_matrix(outer);
        std::cout << ",\"nodal_fields\":"; write_matrix(solution);
        std::cout << ",\"input_power\":[";
        for (int j=0; j<rhs_count; ++j) {
            if (j) std::cout << ',';
            std::cout << pi*bounds.front()/k0*(inner.col(j).conjugate().array()*forcing.col(j).array()).sum().imag();
        }
        std::cout << "],\"output_power\":[";
        for (int j=0; j<rhs_count; ++j) {
            if (j) std::cout << ',';
            std::cout << pi*bounds.back()/k0*(outer.col(j).cwiseAbs2().array()*tout.imag().array()).sum();
        }
        std::cout << "],\"absorption_by_region\":[";
        for (int r=0; r<nr; ++r) {
            if (r) std::cout << ',';
            std::cout << '[';
            for (int j=0; j<rhs_count; ++j) { if (j) std::cout << ','; std::cout << absorption(r,j); }
            std::cout << ']';
        }
        std::cout << "]}\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "annular_fem: " << error.what() << '\n'; return 2;
    }
}
