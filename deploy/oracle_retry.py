"""Creates the watch-this server on Oracle Cloud Always Free, retrying until Oracle has room.

Oracle often answers "Out of capacity" for free ARM machines: this script asks again every
minute or so, in every availability domain of your home region, until it gets one.
It only ever creates Always Free resources (1 OCPU, 6 GB ARM machine; network if missing).

    pip install oci
    python deploy/oracle_retry.py

Needs an API key in ~/.oci/config (Oracle console > your profile > API keys > Add API key).
Also opens ports 80 and 443 in the network, and creates ~/watchthis.key (SSH key) if missing.
Stop it at any time with Ctrl+C; running it again never creates a second machine.
On Windows the computer does not go to sleep while the script runs (the screen may turn off);
normal sleep settings come back as soon as it stops.
"""
from __future__ import annotations

import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

try:
    import oci
except ImportError:
    sys.exit("Install the Oracle library first:  pip install oci")
from oci.core import models as m

NAME = "watchthis"
SHAPE = "VM.Standard.A1.Flex"
OCPUS, MEMORY_GB = 1, 6          # >20 % of memory used by the site: Oracle never sees it as idle
KEY = Path.home() / "watchthis.key"
PUB = Path(str(KEY) + ".pub")
WAIT_S = 75
RUN_MINUTES = float(os.environ.get("RUN_MINUTES") or 0)   # 0 = until it works (GitHub Actions sets it)


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def keep_awake() -> None:
    """Windows: no sleep while this process runs (released automatically when it exits)."""
    if sys.platform != "win32":
        return
    import ctypes

    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    if ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
        log("The computer will stay awake while the script runs (the screen may still turn off)")


def ssh_public_key() -> str:
    """Public key for the machine; makes ~/watchthis.key if there is no key yet."""
    if os.environ.get("WATCHTHIS_SSH_PUB"):      # GitHub Actions: the key made on your PC
        return os.environ["WATCHTHIS_SSH_PUB"].strip()
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    if not KEY.exists():
        key = rsa.generate_private_key(public_exponent=65537, key_size=4096)
        KEY.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.OpenSSH,
                                          serialization.NoEncryption()))
        log(f"New SSH key: {KEY}")
    elif not PUB.exists():
        data = KEY.read_bytes()  # OpenSSH format, or the PEM key downloaded from the Oracle console
        key = (serialization.load_ssh_private_key(data, password=None) if b"OPENSSH" in data
               else serialization.load_pem_private_key(data, password=None))
    else:
        return PUB.read_text().strip()
    pub = key.public_key().public_bytes(serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH)
    PUB.write_text(pub.decode() + " watchthis\n")
    return PUB.read_text().strip()


def all_items(fn, *args, **kw):
    return oci.pagination.list_call_get_all_results(fn, *args, **kw).data


def public_subnet(net, comp: str):
    """An existing public subnet, or a new network with internet access."""
    subs = [s for s in all_items(net.list_subnets, comp)
            if s.lifecycle_state == "AVAILABLE" and not s.prohibit_public_ip_on_vnic]
    if subs:
        log(f"Network: existing subnet {subs[0].display_name}")
        return subs[0]
    log("Network: none found, creating one (free)")
    vcn = net.create_vcn(m.CreateVcnDetails(compartment_id=comp, cidr_blocks=["10.0.0.0/16"],
                                            display_name="watchthis-vcn", dns_label="watchthis")).data
    oci.wait_until(net, net.get_vcn(vcn.id), "lifecycle_state", "AVAILABLE")
    igw = net.create_internet_gateway(m.CreateInternetGatewayDetails(
        compartment_id=comp, vcn_id=vcn.id, is_enabled=True, display_name="watchthis-igw")).data
    oci.wait_until(net, net.get_internet_gateway(igw.id), "lifecycle_state", "AVAILABLE")
    net.update_route_table(vcn.default_route_table_id, m.UpdateRouteTableDetails(route_rules=[
        m.RouteRule(destination="0.0.0.0/0", destination_type="CIDR_BLOCK", network_entity_id=igw.id)]))
    sub = net.create_subnet(m.CreateSubnetDetails(
        compartment_id=comp, vcn_id=vcn.id, cidr_block="10.0.0.0/24", display_name="watchthis-subnet",
        dns_label="public", prohibit_public_ip_on_vnic=False)).data
    return oci.wait_until(net, net.get_subnet(sub.id), "lifecycle_state", "AVAILABLE").data


def open_web_ports(net, subnet) -> None:
    """Lets visitors reach ports 80 and 443 (the SSH port 22 is open by default)."""
    sl = net.get_security_list(subnet.security_list_ids[0]).data
    have = {r.tcp_options.destination_port_range.min for r in sl.ingress_security_rules
            if r.protocol == "6" and r.tcp_options and r.tcp_options.destination_port_range}
    new = [m.IngressSecurityRule(protocol="6", source="0.0.0.0/0", description="watch-this web",
                                 tcp_options=m.TcpOptions(destination_port_range=m.PortRange(min=p, max=p)))
           for p in (80, 443) if p not in have]
    if new:
        net.update_security_list(sl.id, m.UpdateSecurityListDetails(
            ingress_security_rules=sl.ingress_security_rules + new))
        log("Ports 80 and 443 opened")


def ubuntu_image(compute, comp: str) -> str:
    imgs = compute.list_images(comp, operating_system="Canonical Ubuntu", operating_system_version="24.04",
                               shape=SHAPE, sort_by="TIMECREATED", sort_order="DESC").data
    imgs = [i for i in imgs if "Minimal" not in i.display_name] or imgs
    if not imgs:
        sys.exit("No Ubuntu 24.04 image found for the ARM machine in this region.")
    log(f"Image: {imgs[0].display_name}")
    return imgs[0].id


def public_ip(compute, net, comp: str, instance_id: str) -> str | None:
    for att in compute.list_vnic_attachments(comp, instance_id=instance_id).data:
        vnic = net.get_vnic(att.vnic_id).data
        if vnic.public_ip:
            return vnic.public_ip
    return None


def done(compute, net, comp: str, inst) -> None:
    inst = oci.wait_until(compute, compute.get_instance(inst.id), "lifecycle_state", "RUNNING",
                          max_wait_seconds=900).data
    ip = public_ip(compute, net, comp, inst.id)
    print()
    log("The server is ready!")
    print(f"    Public IP: {ip or 'none (add an ephemeral public IP on the VNIC in the console)'}")
    print(f"    SSH key:   {KEY}")
    if ip:
        print(f"    Connect:   ssh -i {KEY} ubuntu@{ip}")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write("ready=true\n")
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(f"## The watchthis server is ready\n\nPublic IP: `{ip}`\n")


def main() -> None:
    try:
        cfg = oci.config.from_file()
        oci.config.validate_config(cfg)
    except Exception as e:  # noqa: BLE001
        sys.exit(f"Oracle API key not set up (~/.oci/config): {e}")
    comp = cfg["tenancy"]
    identity = oci.identity.IdentityClient(cfg)
    compute = oci.core.ComputeClient(cfg)
    net = oci.core.VirtualNetworkClient(cfg)

    for inst in all_items(compute.list_instances, comp):
        if inst.display_name == NAME and inst.lifecycle_state not in ("TERMINATED", "TERMINATING"):
            log(f"A '{NAME}' machine already exists ({inst.lifecycle_state}).")
            return done(compute, net, comp, inst)

    ads = [a.name for a in identity.list_availability_domains(comp).data]
    log(f"Region {cfg['region']}, availability domains: {', '.join(ads)}")
    subnet = public_subnet(net, comp)
    open_web_ports(net, subnet)
    image = ubuntu_image(compute, comp)
    pub = ssh_public_key()

    keep_awake()
    attempt = 0
    stop_at = time.time() + RUN_MINUTES * 60 if RUN_MINUTES else None
    while True:
        if stop_at and time.time() > stop_at:
            log(f"Still no room after {attempt} attempts; the next run will try again")
            return
        for ad in ads:
            attempt += 1
            details = m.LaunchInstanceDetails(
                compartment_id=comp, availability_domain=ad, display_name=NAME, shape=SHAPE,
                shape_config=m.LaunchInstanceShapeConfigDetails(ocpus=OCPUS, memory_in_gbs=MEMORY_GB),
                source_details=m.InstanceSourceViaImageDetails(image_id=image),
                create_vnic_details=m.CreateVnicDetails(subnet_id=subnet.id, assign_public_ip=True),
                metadata={"ssh_authorized_keys": pub})
            try:
                inst = compute.launch_instance(details).data
                log(f"Attempt {attempt}: got a machine in {ad}, starting it...")
                return done(compute, net, comp, inst)
            except oci.exceptions.ServiceError as e:
                text = f"{e.code} {e.message}".lower()
                if "capacity" in text:
                    log(f"Attempt {attempt}: no room in {ad} yet")
                elif e.status == 429:
                    log(f"Attempt {attempt}: Oracle asks to slow down, waiting a bit longer")
                    time.sleep(WAIT_S * 3)
                elif "limitexceeded" in text or "quota" in text:
                    sys.exit(f"Free limit reached: {e.message}\nDelete unused machines in the console first.")
                else:
                    raise
            except (oci.exceptions.RequestException, ConnectionError) as e:
                log(f"Attempt {attempt}: network problem ({e.__class__.__name__}), retrying")
        time.sleep(WAIT_S + random.randint(0, 30))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")
