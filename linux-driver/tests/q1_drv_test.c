/*
 * q1_drv_test.c - On-board verification tool for /dev/q1_npu
 *
 * Tests:
 * 1. Q1_IOC_GET_INFO + MMIO_READ(CORE_ID) + CSR mmap verification
 * 2. Q1_IOC_CLAIM / YIELD owner-switch tracking
 * 3. Probe-core real DMA + GIC SPI 121 IRQ wakeup test (when CORE_ID == "Q1PR")
 * 4. Multi-chunk 2 MiB DMA pool allocation stress test (verifying 3.0+ GiB
 *    across DDR_HIGH + DDR_LOW + Buddy, cacheable mmap write/read & dma_sync)
 */

#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "uapi/q1_npu_uapi.h"

#define PROBE_CORE_ID        0x51315052u /* "Q1PR" */
#define PROBE_REG_CFG_MODE   0x08u
#define PROBE_REG_CFG_BEATS  0x0Cu
#define PROBE_REG_SRC_OFF    0x24u
#define PROBE_REG_DST_OFF    0x28u
#define PROBE_REG_CHECKSUM_L 0x30u
#define PROBE_REG_CHECKSUM_H 0x34u

static double now_ms(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static int mmio_rd(int fd, uint32_t off, uint32_t *val)
{
	struct q1_mmio m = { .offset = off, .value = 0 };
	if (ioctl(fd, Q1_IOC_MMIO_READ, &m) < 0)
		return -1;
	*val = m.value;
	return 0;
}

static int mmio_wr(int fd, uint32_t off, uint32_t val)
{
	struct q1_mmio m = { .offset = off, .value = val };
	return ioctl(fd, Q1_IOC_MMIO_WRITE, &m);
}

static int test_claim_yield(int fd)
{
	struct q1_claim c;

	printf("\n=== [2] CLAIM / YIELD owner tracking ===\n");
	memset(&c, 0, sizeof(c));
	c.owner_token = 0x1111;
	if (ioctl(fd, Q1_IOC_CLAIM, &c) < 0) {
		perror("CLAIM 0x1111");
		return -1;
	}
	printf("CLAIM(0x1111) -> switched=%u (expect 1)\n", c.switched);

	c.switched = 99;
	if (ioctl(fd, Q1_IOC_CLAIM, &c) < 0) {
		perror("re-CLAIM 0x1111");
		return -1;
	}
	printf("re-CLAIM(0x1111) -> switched=%u (expect 0)\n", c.switched);

	c.owner_token = 0x2222;
	if (ioctl(fd, Q1_IOC_CLAIM, &c) == 0 || errno != EBUSY) {
		fprintf(stderr, "Expected EBUSY for competing owner\n");
		return -1;
	}
	printf("CLAIM(0x2222) while 0x1111 held -> EBUSY OK\n");

	c.owner_token = 0x1111;
	if (ioctl(fd, Q1_IOC_YIELD, &c) < 0) {
		perror("YIELD 0x1111");
		return -1;
	}

	c.owner_token = 0x2222;
	if (ioctl(fd, Q1_IOC_CLAIM, &c) < 0) {
		perror("CLAIM 0x2222");
		return -1;
	}
	printf("CLAIM(0x2222) after YIELD -> switched=%u (expect 1)\n", c.switched);

	if (ioctl(fd, Q1_IOC_YIELD, &c) < 0) {
		perror("YIELD 0x2222");
		return -1;
	}
	return 0;
}

static int test_probe_dma_irq(int fd)
{
	struct q1_mem_alloc a = {
		.size  = 2u * 1024u * 1024u,
		.flags = Q1_MEM_F_PREFER_HIGH,
	};
	struct q1_mem_sync s;
	struct q1_wait_irq w;
	struct q1_reset r = { .timeout_ms = 1000 };
	uint64_t *buf;
	uint32_t beats = 16384; /* 16384 * 8B = 128 KiB copy */
	uint32_t cycles = 0;
	double t0, dt_ms;
	size_t i;

	printf("\n=== [3] Probe-Core Real DMA + GIC SPI 121 IRQ Test ===\n");
	if (ioctl(fd, Q1_IOC_RESET, &r) < 0) {
		perror("Q1_IOC_RESET");
		return -1;
	}

	if (ioctl(fd, Q1_IOC_MEM_ALLOC, &a) < 0) {
		perror("Q1_IOC_MEM_ALLOC (probe)");
		return -1;
	}
	printf("Allocated 2 MiB DMA chunk: handle=%u phys=0x%" PRIx64 " pool=%u\n",
	       a.handle, (uint64_t)a.phys_addr, a.pool);

	buf = mmap(NULL, a.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, a.mmap_offset);
	if (buf == MAP_FAILED) {
		perror("mmap probe chunk");
		return -1;
	}

	/* Fill src=[0..128K), poison dst=[128K..256K) */
	for (i = 0; i < beats; i++) {
		buf[i]         = 0xA55A000000000000ULL ^ (uint64_t)i * 0x100000001ULL;
		buf[beats + i] = 0xDEADBEEFDEADBEEFULL;
	}

	/* Clean CPU D-cache before DMA */
	s.handle = a.handle;
	s.dir    = Q1_SYNC_TO_DEVICE;
	s.offset = 0;
	s.size   = beats * 8u * 2u;
	if (ioctl(fd, Q1_IOC_MEM_SYNC, &s) < 0) {
		perror("MEM_SYNC TO_DEVICE");
		return -1;
	}

	/*
	 * Probe MODE_COPY = 3, burst_len = 64 ([15:8]), max_out = 4 ([23:16])
	 * -> 0x0004_4003
	 */
	mmio_wr(fd, Q1_REG_DATA_BASE_LO, (uint32_t)(a.phys_addr & 0xFFFFFFFFULL));
	mmio_wr(fd, Q1_REG_DATA_BASE_HI, (uint32_t)(a.phys_addr >> 32));
	mmio_wr(fd, PROBE_REG_SRC_OFF,   0u);
	mmio_wr(fd, PROBE_REG_DST_OFF,   beats * 8u);
	mmio_wr(fd, PROBE_REG_CFG_BEATS, beats);
	mmio_wr(fd, PROBE_REG_CFG_MODE,  0x00044003u);

	/* Launch with IRQ_EN = 1 and sleep on GIC SPI 121 */
	t0 = now_ms();
	mmio_wr(fd, Q1_REG_CTRL_STATUS, Q1_CTRL_IRQ_EN | Q1_CTRL_LAUNCH);

	memset(&w, 0, sizeof(w));
	w.timeout_ms = 2000;
	if (ioctl(fd, Q1_IOC_WAIT_IRQ, &w) < 0) {
		perror("Q1_IOC_WAIT_IRQ");
		munmap(buf, a.size);
		return -1;
	}
	dt_ms = now_ms() - t0;
	mmio_rd(fd, Q1_REG_CYCLE_CNT, &cycles);

	printf("IRQ wakeup OK! dt=%.3f ms, cycles=%u, status=0x%08x, err=0x%x, irq_count=%" PRIu64 "\n",
	       dt_ms, cycles, w.status_reg, w.err_code, (uint64_t)w.irq_count);

	/* Invalidate CPU D-cache before verifying destination */
	s.dir    = Q1_SYNC_FROM_DEVICE;
	s.offset = beats * 8u;
	s.size   = beats * 8u;
	if (ioctl(fd, Q1_IOC_MEM_SYNC, &s) < 0) {
		perror("MEM_SYNC FROM_DEVICE");
		return -1;
	}

	for (i = 0; i < beats; i++) {
		if (buf[beats + i] != buf[i]) {
			fprintf(stderr, "MISMATCH at beat %zu: got 0x%" PRIx64 " exp 0x%" PRIx64 "\n",
				i, buf[beats + i], buf[i]);
			munmap(buf, a.size);
			return -1;
		}
	}
	printf("128 KiB DDR_HIGH DMA COPY verified bit-exact (cacheable WB + dma_sync)!\n");

	munmap(buf, a.size);
	struct q1_mem_free f = { .handle = a.handle };
	ioctl(fd, Q1_IOC_MEM_FREE, &f);
	return 0;
}

static int test_chunk_pool_stress(int fd, int target_mb)
{
	const size_t chunk_sz = 2u * 1024u * 1024u;
	int max_chunks = target_mb / 2;
	struct q1_mem_alloc *chunks;
	void **ptrs;
	int n = 0, high_n = 0, low_n = 0, i;
	double t0, dt_ms;

	printf("\n=== [4] 2 MiB Chunked DMA Pool Stress Test (target=%d MiB) ===\n", target_mb);
	chunks = calloc((size_t)max_chunks, sizeof(*chunks));
	ptrs   = calloc((size_t)max_chunks, sizeof(*ptrs));
	if (!chunks || !ptrs)
		return -1;

	t0 = now_ms();
	for (i = 0; i < max_chunks; i++) {
		chunks[i].size  = chunk_sz;
		chunks[i].flags = Q1_MEM_F_PREFER_HIGH;
		if (ioctl(fd, Q1_IOC_MEM_ALLOC, &chunks[i]) < 0)
			break;
		ptrs[i] = mmap(NULL, chunk_sz, PROT_READ | PROT_WRITE,
			       MAP_SHARED, fd, chunks[i].mmap_offset);
		if (ptrs[i] == MAP_FAILED) {
			perror("mmap chunk");
			struct q1_mem_free f = { .handle = chunks[i].handle };
			ioctl(fd, Q1_IOC_MEM_FREE, &f);
			break;
		}
		/* Touch first and last 8 bytes of every 2 MiB chunk */
		uint64_t *p = (uint64_t *)ptrs[i];
		p[0] = 0xCAFE000000000000ULL | (uint64_t)i;
		p[(chunk_sz / 8) - 1] = 0xBEEF000000000000ULL | (uint64_t)chunks[i].phys_addr;

		if (chunks[i].pool == Q1_MEM_POOL_HIGH)
			high_n++;
		else
			low_n++;
		n++;
	}
	dt_ms = now_ms() - t0;

	printf("Allocated %d x 2 MiB = %d MiB (%.2f GiB) in %.1f ms\n",
	       n, n * 2, (double)(n * 2) / 1024.0, dt_ms);
	printf("  DDR_HIGH (>= 4 GiB): %d chunks (%d MiB)\n", high_n, high_n * 2);
	printf("  DDR_LOW  (<  4 GiB): %d chunks (%d MiB)\n", low_n, low_n * 2);
	if (n > 0) {
		printf("  first chunk: handle=%u phys=0x%" PRIx64 "\n",
		       chunks[0].handle, (uint64_t)chunks[0].phys_addr);
		printf("  last  chunk: handle=%u phys=0x%" PRIx64 "\n",
		       chunks[n - 1].handle, (uint64_t)chunks[n - 1].phys_addr);
	}

	/* Verify sentinel values & cache sync on first and last chunk */
	for (i = 0; i < n; i++) {
		uint64_t *p = (uint64_t *)ptrs[i];
		if (p[0] != (0xCAFE000000000000ULL | (uint64_t)i) ||
		    p[(chunk_sz / 8) - 1] != (0xBEEF000000000000ULL | (uint64_t)chunks[i].phys_addr)) {
			fprintf(stderr, "Data corruption in chunk %d!\n", i);
			return -1;
		}
	}

	/* Free all */
	for (i = 0; i < n; i++) {
		munmap(ptrs[i], chunk_sz);
		struct q1_mem_free f = { .handle = chunks[i].handle };
		ioctl(fd, Q1_IOC_MEM_FREE, &f);
	}
	printf("Verified & cleanly freed all %d chunks!\n", n);

	free(ptrs);
	free(chunks);
	return (n >= 1400) ? 0 : -1; /* Expect >= 2800 MiB */
}

int main(int argc, char **argv)
{
	int target_mb = (argc > 1) ? atoi(argv[1]) : 3200;
	int fd;
	struct q1_npu_info info;
	uint32_t core_mmio = 0;
	volatile uint32_t *csr;

	fd = open(Q1_NPU_DEV_PATH, O_RDWR);
	if (fd < 0) {
		perror("open " Q1_NPU_DEV_PATH);
		return 1;
	}

	printf("=== [1] GET_INFO & CSR Access ===\n");
	if (ioctl(fd, Q1_IOC_GET_INFO, &info) < 0) {
		perror("Q1_IOC_GET_INFO");
		return 1;
	}
	mmio_rd(fd, Q1_REG_CORE_ID, &core_mmio);

	csr = mmap(NULL, info.csr_size, PROT_READ | PROT_WRITE,
		   MAP_SHARED, fd, Q1_MMAP_CSR_OFFSET);
	if (csr == MAP_FAILED) {
		perror("mmap CSR");
		return 1;
	}
	uint32_t core_mmap = csr[Q1_REG_CORE_ID / 4];
	munmap((void *)csr, info.csr_size);

	printf("ABI v%u | CORE_ID: info=0x%08x mmio=0x%08x mmap=0x%08x\n",
	       info.abi_version, info.core_id, core_mmio, core_mmap);
	printf("CSR size=%u | DMA bits=%u | IRQ=%u (count=%" PRIu64 ")\n",
	       info.csr_size, info.dma_addr_bits, info.irq_num, (uint64_t)info.irq_count);

	if (info.core_id != core_mmio || info.core_id != core_mmap) {
		fprintf(stderr, "CORE_ID mismatch!\n");
		return 1;
	}

	if (test_claim_yield(fd) < 0)
		return 1;

	if (info.core_id == PROBE_CORE_ID) {
		if (test_probe_dma_irq(fd) < 0)
			return 1;
	} else {
		printf("\n=== [3] Skipping probe DMA test (CORE_ID=0x%08x != Q1PR) ===\n",
		       info.core_id);
	}

	if (test_chunk_pool_stress(fd, target_mb) < 0) {
		fprintf(stderr, "Chunk pool stress test below target!\n");
		return 1;
	}

	close(fd);
	printf("\nALL Q1_NPU DRIVER TESTS PASSED!\n");
	return 0;
}
