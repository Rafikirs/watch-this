# Putting watch-this online (Oracle Cloud Always Free + DuckDNS)

Free as long as the Oracle account stays a Free Tier account (never click "Upgrade").

If the console answers "Out of capacity", `python deploy/oracle_retry.py` (after `pip install oci`
and an API key in `~/.oci/config`) retries every minute until it gets the machine; it also creates the
network if needed, opens ports 80/443 and makes `~/watchthis.key`. Steps 1 and 2 are then done.
To keep the PC off, the GitHub workflow `.github/workflows/oracle-retry.yml` runs the same script
almost non-stop once the secrets `OCI_CONFIG`, `OCI_KEY` and `SSH_PUB` exist (run the script once on the PC
first so the network and `~/watchthis.key.pub` exist); the run that gets the machine shows its IP in
its summary and turns the workflow off.

1. Oracle Cloud: create an instance, image **Ubuntu 24.04**, shape **VM.Standard.A1.Flex**
   with **1 OCPU and 6 GB** ("Always Free eligible"), download the SSH key.
   The size matters: Oracle reclaims Always Free machines whose CPU, network *and* memory
   all stay under 20 % for 7 days; the site uses ~1.5 GB, more than 20 % of 6 GB.
2. In the instance's subnet security list, add ingress rules for TCP ports 80 and 443
   from `0.0.0.0/0`.
3. DuckDNS: create the sub-domain (e.g. `watchthis`), keep the token.
4. On the server: `curl -fsSLO https://raw.githubusercontent.com/Rafikirs/watch-this/main/deploy/setup.sh && bash setup.sh watchthis.duckdns.org`
5. From your computer, send the built data (the ratings file is not needed online):
   `tar -czf data.tgz --exclude=data/model/ratings.pkl data/model data/series`
   `scp -i <key> data.tgz ubuntu@<ip>:`
   then on the server: `bash ~/watch-this/deploy/load-data.sh`

Later: `bash ~/watch-this/deploy/update.sh` puts the latest code online; new data = steps 5 again.
Logs: `journalctl -u watchthis -f`.
