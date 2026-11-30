//! Auto-detect active InfiniBand HCA ports for UCX.
//!
//! Multi-HCA GPU nodes often expose both InfiniBand compute HCAs (`ibp0..ibp7`)
//! and host-netns Ethernet/RoCE HCAs (`mlx5_*`). Inside a pod's network
//! namespace, UCX auto-detection attempts to open the host Ethernet HCAs and
//! fails with `Address not valid`. Selecting active `InfiniBand`-link-layer
//! ports plus the pod's active network interfaces lets UCX use native IB RDMA
//! while keeping TCP fallback.
use std::fs;
use std::path::Path;

#[cfg(feature = "nixl")]
use tracing::{debug, info};

#[cfg(feature = "nixl")]
const UCX_NET_DEVICES: &str = "UCX_NET_DEVICES";
#[cfg(feature = "nixl")]
const SYS_INFINIBAND: &str = "/sys/class/infiniband";
#[cfg(feature = "nixl")]
const SYS_NET: &str = "/sys/class/net";

/// Discover active InfiniBand `<hca>:<port>` entries under `ib_root` and
/// non-loopback `up` interfaces under `net_root`.
///
/// Returns `None` if no active InfiniBand ports exist (for example, on
/// Ethernet-only or `kind` nodes), leaving UCX's default selection untouched.
pub fn discover_ucx_net_devices(ib_root: &Path, net_root: &Path) -> Option<String> {
    let mut ib_ports = active_infiniband_ports(ib_root);
    if ib_ports.is_empty() {
        return None;
    }
    ib_ports.sort();

    let mut net_devs = active_net_interfaces(net_root);
    net_devs.sort();
    ib_ports.extend(net_devs);
    Some(ib_ports.join(","))
}

fn active_infiniband_ports(ib_root: &Path) -> Vec<String> {
    let Ok(hcas) = fs::read_dir(ib_root) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for hca in hcas.flatten() {
        let Some(hca_name) = hca.file_name().into_string().ok() else {
            continue;
        };
        let Ok(ports) = fs::read_dir(hca.path().join("ports")) else {
            continue;
        };
        for port in ports.flatten() {
            let Some(port_name) = port.file_name().into_string().ok() else {
                continue;
            };
            let port_dir = port.path();
            let link_layer = fs::read_to_string(port_dir.join("link_layer")).unwrap_or_default();
            if link_layer.trim() != "InfiniBand" {
                continue;
            }
            let state = fs::read_to_string(port_dir.join("state")).unwrap_or_default();
            if state.to_ascii_uppercase().contains("ACTIVE") {
                found.push(format!("{hca_name}:{port_name}"));
            }
        }
    }
    found
}

fn active_net_interfaces(net_root: &Path) -> Vec<String> {
    let Ok(entries) = fs::read_dir(net_root) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let Some(name) = entry.file_name().into_string().ok() else {
            continue;
        };
        if name == "lo" {
            continue;
        }
        let operstate = fs::read_to_string(entry.path().join("operstate")).unwrap_or_default();
        if operstate.trim().eq_ignore_ascii_case("up") {
            found.push(name);
        }
    }
    found
}

/// Set `UCX_NET_DEVICES` to active InfiniBand ports (plus pod netdevs for TCP
/// fallback) when `enabled` is true and `UCX_NET_DEVICES` is not already set.
///
/// # Safety
/// Must be called on the main thread before spawning worker threads.
#[cfg(feature = "nixl")]
pub unsafe fn configure_ucx_net_devices(enabled: bool) {
    if !enabled {
        debug!("auto IB device detection disabled");
        return;
    }
    if std::env::var_os(UCX_NET_DEVICES).is_some() {
        debug!("{UCX_NET_DEVICES} already set; keeping caller value");
        return;
    }
    if let Some(devices) = discover_ucx_net_devices(Path::new(SYS_INFINIBAND), Path::new(SYS_NET)) {
        info!(devices = %devices, "auto-selected UCX_NET_DEVICES for active InfiniBand ports");
        // SAFETY: caller guarantees this runs on the main thread before worker threads exist.
        unsafe { std::env::set_var(UCX_NET_DEVICES, devices) };
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};

    use crate::ib::discover_ucx_net_devices;

    fn scratch(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("snapshotd-ib-{label}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_port(ib_root: &Path, hca: &str, port: &str, link_layer: &str, state: &str) {
        let dir = ib_root.join(hca).join("ports").join(port);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("link_layer"), format!("{link_layer}\n")).unwrap();
        fs::write(dir.join("state"), format!("{state}\n")).unwrap();
    }

    fn write_net(net_root: &Path, iface: &str, operstate: &str) {
        let dir = net_root.join(iface);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("operstate"), format!("{operstate}\n")).unwrap();
    }

    #[test]
    fn selects_active_infiniband_ports_and_up_non_loopback_netdevs() {
        let root = scratch("mixed");
        let ib = root.join("infiniband");
        let net = root.join("net");
        write_port(&ib, "ibp1", "1", "InfiniBand", "4: ACTIVE");
        write_port(&ib, "ibp0", "1", "InfiniBand", "4: ACTIVE");
        write_port(&ib, "ibp2", "1", "InfiniBand", "1: DOWN");
        write_port(&ib, "mlx5_5", "1", "Ethernet", "4: ACTIVE");
        write_port(&ib, "ibp0", "2", "InfiniBand", "1: DOWN");
        write_net(&net, "lo", "unknown");
        write_net(&net, "eth0", "up");
        write_net(&net, "eth1", "down");

        assert_eq!(
            discover_ucx_net_devices(&ib, &net).as_deref(),
            Some("ibp0:1,ibp1:1,eth0")
        );
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn returns_none_without_active_infiniband_ports() {
        let root = scratch("no-ib");
        let ib = root.join("infiniband");
        let net = root.join("net");
        write_port(&ib, "mlx5_0", "1", "Ethernet", "4: ACTIVE");
        write_net(&net, "eth0", "up");

        assert_eq!(discover_ucx_net_devices(&ib, &net), None);
        assert_eq!(discover_ucx_net_devices(&root.join("missing"), &net), None);
        fs::remove_dir_all(root).unwrap();
    }
}
