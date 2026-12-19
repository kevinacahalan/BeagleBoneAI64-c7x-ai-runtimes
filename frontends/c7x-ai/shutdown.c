/* SPDX-License-Identifier: MIT */
/*
 * Clean C7x lifecycle management: mailbox shutdown + remoteproc stop/load/start.
 */
#define _GNU_SOURCE

#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "c7x_ai.h"

#define RP_MBOX_SHUTDOWN 0xFFFFFF14u

int c7x_send_shutdown(void)
{
	volatile uint32_t *mbox;
	int ms;

	mbox = (volatile uint32_t *)map_phys((off_t)C7X_MBOX_BASE, 4096);
	if (!mbox) {
		return -1;
	}
	mbox[(0x40 + 4 * C7X_MBOX_LINUX_TX) / 4] = RP_MBOX_SHUTDOWN;
	for (ms = 0; ms < 500; ms++) {
		if (!(mbox[(0xc0 + 4 * C7X_MBOX_LINUX_TX) / 4] & 0x3fu)) {
			usleep(10000);
			unmap_phys((void *)mbox, 4096);
			return 0;
		}
		usleep(1000);
	}
	unmap_phys((void *)mbox, 4096);
	return -1;
}

static int kernel_sends_shutdown(void)
{
	FILE *f;
	char line[256];
	int found = 0;

	f = fopen("/proc/kallsyms", "r");
	if (!f) {
		/* Conservative fallback: try remoteproc stop first, then mailbox shutdown. */
		return 1;
	}
	while (fgets(line, sizeof(line), f)) {
		if (strstr(line, "notify_shutdown_rproc") != NULL) {
			found = 1;
			break;
		}
	}
	fclose(f);
	return found;
}

int c7x_stop(void)
{
	char state[32];

	if (!rproc_running(C7X_RPROC_NAME, state, sizeof(state))) {
		return 0;
	}
	/*
	 * Kernels with TI's out-of-tree shutdown handshake (notify_shutdown_rproc
	 * in ti_k3_common) send RP_MBOX_SHUTDOWN themselves; sending it beforehand
	 * would park the core before the kernel's own handshake and time out.
	 * Upstream-based 7.3 kernels (both BeagleBoard arm64-k3 and TI 7.3.5) do
	 * not send it, so send RP_MBOX_SHUTDOWN first to avoid a benign -ENODEV
	 * module-reset warning in dmesg.
	 */
	if (!kernel_sends_shutdown()) {
		(void)c7x_send_shutdown();
		if (rproc_write(C7X_RPROC_NAME, "state", "stop") != 0) {
			fprintf(stderr, "failed to stop %s (is running firmware handling RP_MBOX_SHUTDOWN?)\n",
				C7X_RPROC_NAME);
			return -1;
		}
		return 0;
	}
	if (rproc_write(C7X_RPROC_NAME, "state", "stop") == 0) {
		return 0;
	}
	(void)c7x_send_shutdown();
	if (rproc_write(C7X_RPROC_NAME, "state", "stop") != 0) {
		fprintf(stderr, "failed to stop %s (is running firmware handling RP_MBOX_SHUTDOWN?)\n",
			C7X_RPROC_NAME);
		return -1;
	}
	return 0;
}

int c7x_load(const char *fw_name)
{
	volatile struct c7x_ctrl *ctrl;
	int ms;

	if (c7x_stop() != 0) {
		return -1;
	}
	if (rproc_write(C7X_RPROC_NAME, "firmware", fw_name) != 0) {
		fprintf(stderr, "failed to set firmware '%s' on %s\n", fw_name, C7X_RPROC_NAME);
		return -1;
	}
	if (rproc_write(C7X_RPROC_NAME, "state", "start") != 0) {
		fprintf(stderr, "failed to start %s with '%s'\n", C7X_RPROC_NAME, fw_name);
		return -1;
	}
	ctrl = (volatile struct c7x_ctrl *)map_phys((off_t)C7X_CTRL_ADDR, C7X_CTRL_SIZE);
	if (!ctrl) {
		return -1;
	}
	for (ms = 0; ms < 2000; ms++) {
		if (ctrl->magic == C7X_CTRL_MAGIC) {
			unmap_phys((void *)ctrl, C7X_CTRL_SIZE);
			return 0;
		}
		usleep(1000);
	}
	fprintf(stderr, "C7x started, but control magic 0x%08x not seen (got 0x%08x)\n",
		C7X_CTRL_MAGIC, ctrl->magic);
	unmap_phys((void *)ctrl, C7X_CTRL_SIZE);
	return -1;
}
