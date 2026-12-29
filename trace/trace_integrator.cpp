#include "trace_integrator.h"

#include <iostream>
#include <iomanip>
#include <math.h>

// Dormand-Prince Coefficients
static const double c2=1.0/5.0, c3=3.0/10.0, c4=4.0/5.0, c5=8.0/9.0, c6=1.0, c7=1.0;
static const double a21=1.0/5.0;
static const double a31=3.0/40.0, a32=9.0/40.0;
static const double a41=44.0/45.0, a42=-56.0/15.0, a43=32.0/9.0;
static const double a51=19372.0/6561.0, a52=-25360.0/2187.0, a53=64448.0/6561.0, a54=-212.0/729.0;
static const double a61=9017.0/3168.0, a62=-355.0/33.0, a63=46732.0/5247.0, a64=49.0/176.0, a65=-5103.0/18656.0;
static const double b1=35.0/384.0, b3=500.0/1113.0, b4=125.0/192.0, b5=-2187.0/6784.0, b6=11.0/84.0;
static const double e1=71.0/57600.0, e3=-71.0/16695.0, e4=71.0/1920.0, e5=-17253.0/339200.0, e6=22.0/525.0, e7=-1.0/40.0;




trace_integrator::trace_integrator()
{ 
  use_adaptive = false;
  reverse = false;
  toroidal = true;
  period = 2.*M_PI;
  plane = 0.;
  nplanes = 1;
  tpts = 1;
  winding_q = false;
  axis_phi0 = 0.;
  axis_dphi = 1.;
}

bool trace_integrator::integrate_adaptive(int transits, int steps_per_transit, integrator_data* data)
{
    double h = (reverse ? -period : period) / (double)steps_per_transit;
    double tol = 1e-8; 
    double R0_mag, Z0_mag;
    center(&R0_mag, &Z0_mag);

    int transits_count = 0;
    double phi_start = Phi;
    double next_puncture = plane;

    if (data) {
        data->toroidal_transits = 0;
        data->poloidal_transits = 0;
        data->q = 0;
        data->distance = 0.;
    }

    // winding angle about the magnetic axis
    const double phi_begin = Phi;
    const double phi_total = (double)transits * std::abs(period);
    double wind = 0., wind_w = 0., phi_w = 0., last_theta = 0.;
    if (winding_q) {
        double Ra, Za;
        axis(Phi, &Ra, &Za);
        last_theta = std::atan2(Z - Za, R - Ra);
    }

    while (transits_count < transits) {
        double dist_to_plane = next_puncture - Phi;
        bool landing_on_plane = false;
        double h_actual = h;
        
        // Exact landing logic for high-fidelity Poincare plots
        if ((!reverse && h >= dist_to_plane) || (reverse && h <= dist_to_plane)) {
            h_actual = dist_to_plane;
            landing_on_plane = true;
        }

        const double phi_before = Phi;
        if (!step_rk54(h_actual, tol)) {
            if (data && winding_q && wind != 0.)
                data->q = std::abs(2.*M_PI*(Phi - phi_begin)/(period*wind));
            return false;
        }

        if (winding_q) {
            double Ra, Za;
            axis(Phi, &Ra, &Za);
            double theta = std::atan2(Z - Za, R - Ra);
            double dtheta = theta - last_theta;
            if (dtheta > M_PI) dtheta -= 2.*M_PI;
            else if (dtheta < -M_PI) dtheta += 2.*M_PI;
            last_theta = theta;

            // smooth weight that suppresses the end effects of a finite line
            double t = std::abs(0.5*(Phi + phi_before) - phi_begin)/phi_total;
            double w = (t > 0. && t < 1.) ? std::exp(-1./(t*(1. - t))) : 0.;
            wind += dtheta;
            wind_w += w*dtheta;
            phi_w += w*(Phi - phi_before);
            if (data) data->poloidal_transits = (int)(std::abs(wind)/(2.*M_PI));
        }

        if (landing_on_plane) {
            if (winding_q) axis(next_puncture, &R0_mag, &Z0_mag);
            save_puncture(next_puncture, R, Z, Z0_mag, R0_mag);
            next_puncture += (reverse ? -period : period) / (double)nplanes;
            
            if (std::abs(Phi - phi_start) >= std::abs(period)) {
                transits_count++;
                phi_start = Phi;
                if (data) data->toroidal_transits++;
            }
        } else {
            h = h_actual; // Update suggested h for next adaptive step
        }
    }

    if (data && winding_q)
        data->q = (wind_w != 0.) ? std::abs(2.*M_PI*phi_w/(period*wind_w)) : 0.;

    return true;
}

bool trace_integrator::step_rk54(double& h, double tol)
{
    double br, bphi, bz;
    double k1r, k1z, k2r, k2z, k3r, k3z, k4r, k4z, k5r, k5z, k6r, k6z;

    auto get_deriv = [&](double r_in, double phi_in, double z_in, double& dr_out, double& dz_out) {
        if (!eval(r_in, phi_in, z_in, &br, &bphi, &bz)) return false;
        double factor = (toroidal ? r_in : 1.0) / bphi;
        dr_out = br * factor;
        dz_out = bz * factor;
        return true;
    };

    if (!get_deriv(R, Phi, Z, k1r, k1z)) return false;
    if (!get_deriv(R + h*a21*k1r, Phi + h*c2, Z + h*a21*k1z, k2r, k2z)) return false;
    if (!get_deriv(R + h*(a31*k1r + a32*k2r), Phi + h*c3, Z + h*(a31*k1z + a32*k2z), k3r, k3z)) return false;
    if (!get_deriv(R + h*(a41*k1r + a42*k2r + a43*k3r), Phi + h*c4, Z + h*(a41*k1z + a42*k2z + a43*k3z), k4r, k4z)) return false;
    if (!get_deriv(R + h*(a51*k1r + a52*k2r + a53*k3r + a54*k4r), Phi + h*c5, Z + h*(a51*k1z + a52*k2z + a53*k3z + a54*k4z), k5r, k5z)) return false;
    if (!get_deriv(R + h*(a61*k1r + a62*k2r + a63*k3r + a64*k4r + a65*k5r), Phi + h*c6, Z + h*(a61*k1z + a62*k2z + a63*k3z + a64*k4z + a65*k5z), k6r, k6z)) return false;

    double R_next = R + h*(b1*k1r + b3*k3r + b4*k4r + b5*k5r + b6*k6r);
    double Z_next = Z + h*(b1*k1z + b3*k3z + b4*k4z + b5*k5z + b6*k6z);

    double k7r, k7z;
    if (!get_deriv(R_next, Phi + h, Z_next, k7r, k7z)) return false;
    double err_r = std::abs(h*(e1*k1r + e3*k3r + e4*k4r + e5*k5r + e6*k6r + e7*k7r));
    double err_z = std::abs(h*(e1*k1z + e3*k3z + e4*k4z + e5*k5z + e6*k6z + e7*k7z));
    double total_err = std::max(err_r, err_z);

    if (total_err <= tol || std::abs(h) < 1e-10) {
        R = R_next; Z = Z_next; Phi += h;
        h *= std::min(5.0, std::max(0.1, 0.9 * std::pow(tol / total_err, 0.2)));
        return true;
    } else {
        h *= 0.9 * std::pow(tol / total_err, 0.25);
        return step_rk54(h, tol); 
    }
}

void trace_integrator::save_puncture(double pl, double R_p, double Z_p, double Z0, double R0) {
    double theta_plot = std::atan2(Z_p - Z0, R_p - R0) * 180.0 / M_PI;
    double psi_plot;
    if (!eval_psi(R_p, pl, Z_p, &psi_plot)) psi_plot = 0;

    file << std::setiosflags(std::ios::scientific) << std::setw(20) << std::setprecision(12) 
         << pl * 180.0 / M_PI << std::setw(20) << R_p << std::setw(20) << Z_p 
         << std::setw(20) << theta_plot << std::setw(20) << psi_plot << std::endl;
}

trace_integrator::~trace_integrator()
{
  close_file();
}


bool trace_integrator::eval(const double r, const double phi, const double z, 
			    double* br, double* bphi, double* bz)
{
  double m[3], x[3];

  x[0] = r;
  x[1] = phi;
  x[2] = z;

  *br = 0.;
  *bphi = 0.;
  *bz = 0.;
      
  trace_source_list::iterator i = sources.begin();

  while(i != sources.end()) {
    int result = i->field->eval(x, m, i->hint);
    if(result != FIO_SUCCESS)
      return false;
    *br   += m[0];
    *bphi += m[1];
    *bz   += m[2];
    i++;
  }

  return true;
}

bool trace_integrator::eval_psi(const double r, const double phi, const double z, 
			    double* psi)
{
  if(!sources[0].psi_norm)
    return false;
  
  double x[3];
  x[0] = r;
  x[1] = phi;
  x[2] = z;

  int result = sources[0].psi_norm->eval(x, psi, sources[0].hint);
  if(result != FIO_SUCCESS)
    return false;

  return true;
}

bool trace_integrator::open_file(const char* filename)
{
  if(file.is_open()) close_file();

  file.open(filename, std::fstream::out | std::fstream::trunc);

  if(!file) return false;
  return true;
}

bool trace_integrator::close_file()
{
  file.close();

  return true;
}

void trace_integrator::set_reverse(const bool r)
{
  reverse = r;
}

bool trace_integrator::set_pos(const double r,const double phi,const double z)
{
  R = r;
  Phi = phi;
  Z = z;

  return true;
}

bool trace_integrator::center(double* R0, double* Z0) const
{
  if(sources.size()==0)
    return false;

  *R0 = sources[0].magaxis[0];
  *Z0 = sources[0].magaxis[1];

  return true;
}


// Follow the field line from (*r, phi0, *z) over one period with n RK4 steps.
// If r_sum and z_sum are given, the position before each step is added to them.
bool trace_integrator::period_map(const double phi0, const int n,
				  double* r, double* z,
				  double* r_sum, double* z_sum)
{
  double dphi = (reverse ? -period : period)/(double)n;

  R = *r;
  Phi = phi0;
  Z = *z;
  for(int k=0; k<n; k++) {
    if(r_sum) r_sum[k] += R;
    if(z_sum) z_sum[k] += Z;
    if(!step_rk4(dphi)) return false;
  }
  *r = R;
  *z = Z;

  return true;
}

// Find the magnetic axis as the closed field line near (r0, phi0, z0), and
// tabulate it over one period.  The axis is the fixed point of the map of one
// period, found by Newton iteration; the fixed point has to be elliptic
// (field lines rotate about it), which excludes X-points and the points of a
// surface with integer q.  If the iteration fails and average_fallback is
// set, the axis is estimated from the average position of the field line
// through (r0, phi0, z0).
bool trace_integrator::find_axis(const double r0, const double phi0,
				 const double z0, const int steps_per_transit,
				 const bool average_fallback)
{
  const int n = steps_per_transit;
  const double tol = 1e-10*fabs(r0) + 1e-14;
  const double d = 1e-4*fabs(r0) + 1e-8;       // finite difference step
  const double max_shift = 0.2*fabs(r0);       // largest accepted distance from the seed
  double r = r0, z = z0;
  bool found = false;

  for(int it=0; it<40; it++) {
    double pr = r, pz = z;
    if(!period_map(phi0, n, &pr, &pz)) break;
    double fr = pr - r, fz = pz - z;

    double ar = r + d, az = z;
    double br = r, bz = z + d;
    if(!period_map(phi0, n, &ar, &az)) break;
    if(!period_map(phi0, n, &br, &bz)) break;

    // Jacobian of (map - identity).  Its determinant is 2 - trace(Jacobian of
    // the map) = 2 - 2 cos(rotation angle) at an elliptic fixed point, zero
    // on a surface with integer q, and negative at an X-point.
    double j11 = (ar - pr)/d - 1., j12 = (br - pr)/d;
    double j21 = (az - pz)/d,      j22 = (bz - pz)/d - 1.;
    double det = j11*j22 - j12*j21;

    if(sqrt(fr*fr + fz*fz) < tol) {
      found = (det > 1e-6 && det < 4.5);
      break;
    }
    if(fabs(det) < 1e-10) break;

    double sr = -( j22*fr - j12*fz)/det;
    double sz = -(-j21*fr + j11*fz)/det;
    double s = sqrt(sr*sr + sz*sz);
    if(s > 0.25*max_shift) { sr *= 0.25*max_shift/s; sz *= 0.25*max_shift/s; }
    r += sr;
    z += sz;
    if(sqrt((r-r0)*(r-r0) + (z-z0)*(z-z0)) > max_shift) break;
  }

  axis_R.assign(n, 0.);
  axis_Z.assign(n, 0.);
  axis_phi0 = phi0;
  axis_dphi = (reverse ? -period : period)/(double)n;

  if(found) {
    double pr = r, pz = z;
    if(!period_map(phi0, n, &pr, &pz, &axis_R[0], &axis_Z[0])) found = false;
  }

  if(!found && average_fallback) {
    // average position of the line through the seed point
    const int m = 20;
    axis_R.assign(n, 0.);
    axis_Z.assign(n, 0.);
    r = r0;
    z = z0;
    found = true;
    for(int k=0; k<m; k++) {
      if(!period_map(phi0, n, &r, &z, &axis_R[0], &axis_Z[0])) {
	found = false;
	break;
      }
    }
    for(int k=0; k<n; k++) {
      axis_R[k] /= (double)m;
      axis_Z[k] /= (double)m;
    }
  }

  if(!found) {
    axis_R.clear();
    axis_Z.clear();
  }

  return found;
}

// Position of the magnetic axis at toroidal angle phi (periodic, linear
// interpolation of the table made by find_axis)
void trace_integrator::axis(const double phi, double* r, double* z) const
{
  const int n = axis_R.size();
  if(n == 0) {
    center(r, z);
    return;
  }

  double x = (phi - axis_phi0)/axis_dphi;
  x -= floor(x/(double)n)*(double)n;
  int k = (int)x;
  double f = x - (double)k;
  if(k >= n) { k = 0; f = 0.; }
  int k1 = (k + 1) % n;

  *r = axis_R[k]*(1. - f) + axis_R[k1]*f;
  *z = axis_Z[k]*(1. - f) + axis_Z[k1]*f;
}


bool trace_integrator::get_surface(const double r0, const double phi0, 
				   const double z0, const double ds, 
				   double** r, double** z, int* n)
{
  if(sources.size()==0)
    return false;

  return true;
  //  return sources[0]->get_surface(r0, phi0, z0, ds, r, z, n);
}


bool trace_integrator::integrate(int transits, int steps_per_transit, 
				 integrator_data* data)
{
  double dphi;
  bool plot, result;
  int i, k=0;
  int steps = transits*steps_per_transit + 1;
  bool ptrans, add = false;
  double avg_steps_per_pol_transit;
  double steps_since_pol_transit;
  double pd = (reverse ? -period : period);

  if(data) {
    data->toroidal_transits = 0;
    data->poloidal_transits = 0;
    data->q = 0;
    data->distance = 0.;
    avg_steps_per_pol_transit = 0;
    steps_since_pol_transit = 0;
  }

  double R0, Z0;
  center(&R0,&Z0);

  dphi = pd/(double)steps_per_transit;

  // winding angle about the magnetic axis
  double wind = 0., wind_w = 0., wsum = 0., last_theta = 0.;
  if(data && winding_q) {
    double Ra, Za;
    axis(Phi, &Ra, &Za);
    last_theta = atan2(Z - Za, R - Ra);
  }

  for(i=0; i<steps; i++) {

    double next_Phi = Phi + dphi;
    if(reverse) {
      if(next_Phi <= pd) {
	next_Phi -= pd;
	Phi -= pd;
      }
    } else {
      if(next_Phi >= pd) {
	next_Phi -= pd;
	Phi -= pd;
      }
    }

    double last_R = R;
    double last_Phi = Phi;
    double last_Z = Z;
    double pl;

    // if Phi will pass through the plotting plane on this step, plot intercept
    if(nplanes <=1) {
      if(reverse) {
	plot = (Phi > plane && next_Phi <= plane);
      } else  {
	plot = (Phi < plane && next_Phi >= plane);
      }
      pl = plane;
    } else {
      for(int j=0; j<nplanes; j++) {
	pl = pd*(double)j/(double)nplanes + plane;
	if(reverse) {
	  plot = (Phi > pl && next_Phi <= pl);
	} else {
	  plot = (Phi < pl && next_Phi >= pl);
	}
	if(plot) break;
      }
    }

      
    // shift derivatives at previous timesteps for predictor-correctors
    for(int j=3; j>0; j--) {
      dr[j] = dr[j-1];
      dz[j] = dz[j-1];
    }

    // take timestep
    //result = step_euler(dphi);
    result = step_rk4(dphi);
    //    result = step_rk3(dphi);
    //result = (i < 4) ? step_rk4(dphi) : step_predcorr(dphi);

    if(!result) {
      if(data && winding_q && wind != 0.)
	data->q = fabs(2.*M_PI*dphi*(double)i/(pd*wind));
      return false;
    }

    if(data) {
      if(toroidal) {
	data->distance += 
	  sqrt((R-last_R)*(R-last_R) + (Z-last_Z)*(Z-last_Z)
	       + R*last_R*dphi*dphi);
      } else {
	data->distance += 
	  sqrt((R-last_R)*(R-last_R) + (Z-last_Z)*(Z-last_Z)
	       + dphi*dphi);
      }

      // count toroidal transits
      k++;
      if(k==steps_per_transit) {
	k = 0;
	data->toroidal_transits++;
      }

      if(winding_q) {
	// accumulate the poloidal angle about the magnetic axis at this
	// toroidal angle
	double Ra, Za;
	axis(Phi, &Ra, &Za);
	double theta = atan2(Z - Za, R - Ra);
	double dtheta = theta - last_theta;
	if(dtheta > M_PI) dtheta -= 2.*M_PI;
	else if(dtheta < -M_PI) dtheta += 2.*M_PI;
	last_theta = theta;

	// smooth weight that suppresses the end effects of a finite line
	double t = ((double)i + 0.5)/(double)steps;
	double w = exp(-1./(t*(1.-t)));
	wind += dtheta;
	wind_w += w*dtheta;
	wsum += w;
	data->poloidal_transits = (int)(fabs(wind)/(2.*M_PI));
      } else {
	// count poloidal transits
	ptrans = false;
	if     (last_Z < Z0 && Z >= Z0) ptrans = true;
	else if(last_Z > Z0 && Z <= Z0) ptrans = true;
	if(ptrans) {
	  if(add) {
	    data->poloidal_transits++;
	    data->q = (double)data->toroidal_transits/
	      (double)data->poloidal_transits;
	    avg_steps_per_pol_transit =
	      (double)(avg_steps_per_pol_transit * (data->poloidal_transits - 1.)
		       + steps_since_pol_transit) / (double)(data->poloidal_transits);
	    steps_since_pol_transit = 0;
	  }
	  add = !add;
	} else {
	  steps_since_pol_transit++;
	}
      }
    }
    if(plot) {
      double f = (pl - last_Phi)/dphi;

      double R_plot = R*f + last_R*(1.-f);
      double Z_plot = Z*f + last_Z*(1.-f);
      double R_c = R0, Z_c = Z0;
      if(winding_q) axis(pl, &R_c, &Z_c);
      double theta_plot = atan2(Z_plot - Z_c, R_plot - R_c)*180./M_PI;
      double psi_plot;
      if(!eval_psi(R_plot, plane, Z_plot, &psi_plot))
	psi_plot = 0;

      file << std::setiosflags(std::ios::scientific)
	   << std::setw(20) << std::setprecision(12) 
	   << pl*180./M_PI
	   << std::setiosflags(std::ios::scientific)
	   << std::setw(20) << std::setprecision(12) 
	   << R_plot 
	   << std::setiosflags(std::ios::scientific) 
	   << std::setw(20) << std::setprecision(12)
	   << Z_plot
	   << std::setiosflags(std::ios::scientific)
	   << std::setw(20) << std::setprecision(12)
	   << theta_plot
	   << std::setiosflags(std::ios::scientific) 
	   << std::setw(20) << std::setprecision(12)
	   << psi_plot << std::endl;
    }
  }

  if(data) {
    if(winding_q) {
      // q = toroidal transits per poloidal turn of the winding angle
      data->q = (wind_w != 0.) ? fabs(2.*M_PI*dphi*wsum/(pd*wind_w)) : 0.;
    } else {
      double denom = data->poloidal_transits
	+ (double)steps_since_pol_transit/avg_steps_per_pol_transit;
      data->q = (double)data->toroidal_transits/denom;
    }
  }
    
  return true;
}

bool trace_integrator::step_euler(double dphi)
{
  double b_r, b_phi, b_z;

  if(!eval(R,Phi,Z,&b_r,&b_phi,&b_z))
    return false;

  Phi += dphi;
  dr[0] = R*b_r/b_phi;
  dz[0] = R*b_z/b_phi;

  R += dphi*dr[0];
  Z += dphi*dz[0];

  return true;
}

bool trace_integrator::step_rk3(double dphi)
{
  double b_r, b_phi, b_z, dR, dZ;

  if(!eval(R,Phi,Z,&b_r,&b_phi,&b_z))
    return false;

  Phi += dphi/2.;
  double k1_R = R*dphi*b_r/b_phi;
  double k1_Z = R*dphi*b_z/b_phi;
   
  if(!eval(R + k1_R/2.,Phi,Z + k1_Z/2.,&b_r,&b_phi,&b_z))
    return false;

  Phi += dphi/2.;
  double k2_R = (R+k1_R/2.)*dphi*b_r/b_phi;
  double k2_Z = (R+k1_R/2.)*dphi*b_z/b_phi;
  
  if(!eval(R - k1_R + 2.*k2_R,Phi,Z - k1_Z + 2.*k2_Z,&b_r,&b_phi,&b_z))
    return false;

  double k3_R = (R-k1_R+2.*k2_R)*dphi*b_r/b_phi;
  double k3_Z = (R-k1_R+2.*k2_R)*dphi*b_z/b_phi;

  dR = k1_R/6. + 2.*k2_R/3. + k3_R/6.;
  dZ = k1_Z/6. + 2.*k2_Z/3. + k3_Z/6.;

  R += dR;
  Z += dZ;

  // store the derivative at the current step
  // for use with predictor-corrector methods
  dr[0] = dR/dphi;
  dz[0] = dZ/dphi;

  return true;
}


bool trace_integrator::step_rk4(double dphi)
{
  double b_r, b_phi, b_z, dR, dZ;
  double RR = toroidal ? R : 1.;

  if(!eval(R,Phi,Z,&b_r,&b_phi,&b_z))
    return false;

  Phi += dphi/2.;

  double k1_R = RR*dphi*b_r/b_phi;
  double k1_Z = RR*dphi*b_z/b_phi;
   
  if(!eval(R + k1_R/2.,Phi,Z + k1_Z/2.,&b_r,&b_phi,&b_z))
    return false;

  RR = toroidal ? (R+k1_R/2.) : 1.;
  double k2_R = RR*dphi*b_r/b_phi;
  double k2_Z = RR*dphi*b_z/b_phi;

  if(!eval(R + k2_R/2.,Phi,Z + k2_Z/2.,&b_r,&b_phi,&b_z))
    return false;

  Phi += dphi/2.;
  RR = toroidal ? (R+k2_R/2.) : 1.;
  double k3_R = RR*dphi*b_r/b_phi;
  double k3_Z = RR*dphi*b_z/b_phi;
  
  if(!eval(R + k3_R,Phi,Z + k3_Z,&b_r,&b_phi,&b_z))
    return false;

  RR = toroidal ? (R+k3_R) : 1.;
  double k4_R = RR*dphi*b_r/b_phi;
  double k4_Z = RR*dphi*b_z/b_phi;

  dR = k1_R/6. + k2_R/3. + k3_R/3. + k4_R/6.;
  dZ = k1_Z/6. + k2_Z/3. + k3_Z/3. + k4_Z/6.;

  R += dR;
  Z += dZ;

  // store the derivative at the current step
  // for use with predictor-corrector methods
  dr[0] = dR/dphi;
  dz[0] = dZ/dphi;

  return true;
}

bool trace_integrator::step_predcorr(double dphi)
{
  double b_r, b_phi, b_z;
  double h12 = dphi/12.;

  // Adams-Bashforth predictor step
  double dR = h12*(23.*dr[1] - 16.*dr[2] + 5.*dr[3]);
  double dZ = h12*(23.*dz[1] - 16.*dz[2] + 5.*dz[3]);
  Phi += dphi;

  // Derivative evaulation
  if(!eval(R+dR,Phi,Z+dZ,&b_r,&b_phi,&b_z))
    return false;

  dr[0] = (R+dR)*b_r/b_phi;
  dz[0] = (R+dR)*b_z/b_phi;

  // Adams-Moulton corrector step
  R += h12*(5.*dr[0] + 8.*dr[1] - dr[2]);
  Z += h12*(5.*dz[0] + 8.*dz[1] - dz[2]);

  return true;
}
