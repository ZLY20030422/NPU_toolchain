# Environment Memory

## Docker toolchain container

- Container name: `toolchain_container`
- Container ID seen locally: `68b401438748`
- Image: `npu_toolchain_prebuild:v1`
- Default command: `tail -f /dev/null`
- Host repo path: `/home/zbn/code/toolchain_workdir/workdir/gitee_toolchain`
- Container mapped repo path: `/workdir/gitee_toolchain`

The same repository files are visible from both sides:

```text
host:      /home/zbn/code/toolchain_workdir/workdir/gitee_toolchain
container: /workdir/gitee_toolchain
```

Check current status:

```bash
docker ps
```

Enter the running container:

```bash
docker exec -it -w /workdir/gitee_toolchain toolchain_container bash
```

If the container is stopped, start it first:

```bash
docker start toolchain_container
docker exec -it -w /workdir/gitee_toolchain toolchain_container bash
```

Restart and enter:

```bash
docker restart toolchain_container
docker exec -it -w /workdir/gitee_toolchain toolchain_container bash
```

List all containers, including stopped ones:

```bash
docker ps -a
```

Run one command inside the container from the host:

```bash
docker exec -w /workdir/gitee_toolchain toolchain_container <command>
```

Examples:

```bash
docker exec -w /workdir/gitee_toolchain toolchain_container pwd
docker exec -w /workdir/gitee_toolchain toolchain_container make -C sim/vcs/script/case_yinglong all
```

Run commands directly on the host against the mapped repository:

```bash
cd /home/zbn/code/toolchain_workdir/workdir/gitee_toolchain
<command>
```

If currently inside the container and a command must run on the host, exit the container shell first or open a separate host terminal, then use the host repo path above.
