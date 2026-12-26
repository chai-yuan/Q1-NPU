// SPDX-License-Identifier: GPL-2.0
/*
 * q1_npu_drv.c - Linux platform/misc driver for the Q1-NPU PL accelerator
 *
 * Features:
 * - Binds to DT node compatible = "q1,npu" / "q1,npu-v3" / "q1,npu-v4"
 * - Safe probe even before PL bitstream is loaded (lazy CSR access)
 * - Dual-pool DMA allocator (device high CMA + default low CMA + buddy fallback)
 *   supporting 1 MiB / 2 MiB chunked pools up to 3+ GiB on 4 GiB ZynqMP
 * - Default Write-Back cacheable mmap() with range-based dma_sync_single_*
 *   and optional Write-Combine (coherent) allocation
 * - Refcounted VMAs (safe against out-of-order munmap / crash / fork)
 * - GIC level-high IRQ handling with W1C ack + hybrid SUBMIT / MMIO+WAIT_IRQ
 * - Cross-process owner tracking (CLAIM / YIELD) for volatile on-chip state
 * - Human-readable `cat /dev/q1_npu` status dump
 */

#include <linux/atomic.h>
#include <linux/completion.h>
#include <linux/delay.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/idr.h>
#include <linux/interrupt.h>
#include <linux/io.h>
#include <linux/jiffies.h>
#include <linux/kref.h>
#include <linux/miscdevice.h>
#include <linux/mm.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/of_reserved_mem.h>
#include <linux/platform_device.h>
#include <linux/slab.h>
#include <linux/spinlock.h>
#include <linux/uaccess.h>

#include "uapi/q1_npu_uapi.h"

#define Q1_DRV_NAME             "q1_npu"
#define Q1_DEFAULT_TIMEOUT_MS   5000u
#define Q1_RESET_TIMEOUT_MS     1000u
#define Q1_MAX_HANDLES          0x100000 /* 1M handles per fd */
#define Q1_HIGH_DDR_BOUNDARY    0x100000000ULL /* 4 GiB */

struct q1_dev {
	struct device       *dev;          /* Platform dev (bound to q1_cma_high) */
	struct device       *low_dev;      /* Misc dev (uses default linux,cma, 32-bit) */
	struct miscdevice    miscdev;

	void __iomem        *csr;
	phys_addr_t          csr_phys;
	resource_size_t      csr_size;

	int                  irq;
	struct completion    irq_done;
	spinlock_t           irq_lock;
	u64                  irq_count;
	u32                  irq_status;
	u32                  irq_err_code;

	struct mutex         hw_lock;      /* Serializes SUBMIT / RESET */

	/* Cross-process owner tracking for CLAIM / YIELD */
	struct mutex         owner_lock;
	struct file         *last_owner_file;
	u64                  last_owner_token;
	struct file         *active_owner_file;
	u64                  active_owner_token;

	/* Global allocation telemetry */
	atomic_t             active_chunks;
	atomic64_t           active_bytes;
};

struct q1_file_ctx {
	struct q1_dev       *q1;
	struct mutex         buf_lock;
	struct idr           bufs;         /* handle (1..N) -> struct q1_buf* */
};

struct q1_buf {
	struct kref          ref;
	struct q1_dev       *q1;
	struct device       *alloc_dev;    /* q1->dev or q1->low_dev */
	size_t               size;
	dma_addr_t           dma_addr;
	struct page         *pages;        /* Non-NULL for WB (dma_alloc_pages) */
	void                *wc_vaddr;     /* Non-NULL for WC (dma_alloc_coherent) */
	u32                  flags;
	u32                  pool;
};

static inline u32 q1_csr_read(struct q1_dev *q1, u32 off)
{
	return readl(q1->csr + off);
}

static inline void q1_csr_write(struct q1_dev *q1, u32 off, u32 val)
{
	writel(val, q1->csr + off);
}

/* ------------------------------------------------------------------------- */
/* Buffer lifecycle & refcounted VMA ops                                     */
/* ------------------------------------------------------------------------- */

static void q1_buf_release(struct kref *kref)
{
	struct q1_buf *buf = container_of(kref, struct q1_buf, ref);
	struct q1_dev *q1 = buf->q1;

	if (buf->wc_vaddr) {
		dma_free_coherent(buf->alloc_dev, buf->size,
				  buf->wc_vaddr, buf->dma_addr);
	} else if (buf->pages) {
		dma_free_pages(buf->alloc_dev, buf->size,
			       buf->pages, buf->dma_addr, DMA_BIDIRECTIONAL);
	}

	atomic_dec(&q1->active_chunks);
	atomic64_sub(buf->size, &q1->active_bytes);
	kfree(buf);
}

static void q1_vma_open(struct vm_area_struct *vma)
{
	struct q1_buf *buf = vma->vm_private_data;

	if (buf)
		kref_get(&buf->ref);
}

static void q1_vma_close(struct vm_area_struct *vma)
{
	struct q1_buf *buf = vma->vm_private_data;

	if (buf) {
		vma->vm_private_data = NULL;
		kref_put(&buf->ref, q1_buf_release);
	}
}

static const struct vm_operations_struct q1_vm_ops = {
	.open  = q1_vma_open,
	.close = q1_vma_close,
};

static int q1_try_alloc_on_dev(struct device *alloc_dev, struct q1_buf *buf,
			       size_t size, u32 flags)
{
	gfp_t gfp = GFP_KERNEL | __GFP_NOWARN;
	dma_addr_t dma_addr = 0;

	if (flags & Q1_MEM_F_WC) {
		void *vaddr = dma_alloc_coherent(alloc_dev, size, &dma_addr, gfp);

		if (!vaddr)
			return -ENOMEM;

		if ((flags & Q1_MEM_F_HIGH_ONLY) && dma_addr < Q1_HIGH_DDR_BOUNDARY) {
			dma_free_coherent(alloc_dev, size, vaddr, dma_addr);
			return -ENOMEM;
		}
		if ((flags & Q1_MEM_F_LOW_ONLY) &&
		    (dma_addr + size > Q1_HIGH_DDR_BOUNDARY)) {
			dma_free_coherent(alloc_dev, size, vaddr, dma_addr);
			return -ENOMEM;
		}

		buf->alloc_dev = alloc_dev;
		buf->wc_vaddr  = vaddr;
		buf->dma_addr  = dma_addr;
		buf->pool      = (dma_addr >= Q1_HIGH_DDR_BOUNDARY) ?
				 Q1_MEM_POOL_HIGH : Q1_MEM_POOL_LOW;
		return 0;
	} else {
		struct page *pages = dma_alloc_pages(alloc_dev, size, &dma_addr,
						     DMA_BIDIRECTIONAL, gfp);
		if (!pages)
			return -ENOMEM;

		if ((flags & Q1_MEM_F_HIGH_ONLY) && dma_addr < Q1_HIGH_DDR_BOUNDARY) {
			dma_free_pages(alloc_dev, size, pages, dma_addr,
				       DMA_BIDIRECTIONAL);
			return -ENOMEM;
		}
		if ((flags & Q1_MEM_F_LOW_ONLY) &&
		    (dma_addr + size > Q1_HIGH_DDR_BOUNDARY)) {
			dma_free_pages(alloc_dev, size, pages, dma_addr,
				       DMA_BIDIRECTIONAL);
			return -ENOMEM;
		}

		buf->alloc_dev = alloc_dev;
		buf->pages     = pages;
		buf->dma_addr  = dma_addr;
		buf->pool      = (dma_addr >= Q1_HIGH_DDR_BOUNDARY) ?
				 Q1_MEM_POOL_HIGH : Q1_MEM_POOL_LOW;
		return 0;
	}
}

/* ------------------------------------------------------------------------- */
/* Hardware IRQ handler & reset helper                                       */
/* ------------------------------------------------------------------------- */

static irqreturn_t q1_irq_handler(int irq, void *data)
{
	struct q1_dev *q1 = data;
	u32 status, err_code;
	unsigned long flags;

	status = q1_csr_read(q1, Q1_REG_CTRL_STATUS);
	if (!(status & (Q1_CTRL_DONE | Q1_CTRL_ERROR)))
		return IRQ_NONE;

	err_code = q1_csr_read(q1, Q1_REG_ERR_CODE);

	/*
	 * Deassert level-high IRQ: write W1C to DONE|ERROR and clear IRQ_EN
	 * (bit 8 = 0) so the GIC will not re-trigger until the next launch.
	 */
	q1_csr_write(q1, Q1_REG_CTRL_STATUS,
		     status & (Q1_CTRL_DONE | Q1_CTRL_ERROR));

	spin_lock_irqsave(&q1->irq_lock, flags);
	q1->irq_count++;
	q1->irq_status   = status;
	q1->irq_err_code = err_code;
	spin_unlock_irqrestore(&q1->irq_lock, flags);

	complete(&q1->irq_done);
	return IRQ_HANDLED;
}

static int q1_hw_reset_locked(struct q1_dev *q1, u32 timeout_ms, u32 *out_status)
{
	unsigned long deadline;
	u32 status;

	if (timeout_ms == 0)
		timeout_ms = Q1_RESET_TIMEOUT_MS;

	/* Assert soft reset and disable IRQ */
	q1_csr_write(q1, Q1_REG_CTRL_STATUS, Q1_CTRL_SOFT_RESET);

	deadline = jiffies + msecs_to_jiffies(timeout_ms);
	do {
		status = q1_csr_read(q1, Q1_REG_CTRL_STATUS);
		if (!(status & Q1_CTRL_BUSY))
			break;
		usleep_range(50, 200);
	} while (time_before(jiffies, deadline));

	/* Clear any latched DONE/ERROR bits */
	if (status & (Q1_CTRL_DONE | Q1_CTRL_ERROR))
		q1_csr_write(q1, Q1_REG_CTRL_STATUS,
			     Q1_CTRL_DONE | Q1_CTRL_ERROR);

	reinit_completion(&q1->irq_done);
	status = q1_csr_read(q1, Q1_REG_CTRL_STATUS);
	if (out_status)
		*out_status = status;

	return (status & Q1_CTRL_BUSY) ? -ETIMEDOUT : 0;
}

/* ------------------------------------------------------------------------- */
/* ioctl implementations                                                     */
/* ------------------------------------------------------------------------- */

static long q1_ioctl_get_info(struct q1_dev *q1, void __user *arg)
{
	struct q1_npu_info info;
	unsigned long flags;

	memset(&info, 0, sizeof(info));
	info.abi_version   = Q1_NPU_ABI_VERSION;
	info.core_id       = q1_csr_read(q1, Q1_REG_CORE_ID);
	info.status_reg    = q1_csr_read(q1, Q1_REG_CTRL_STATUS);
	info.csr_size      = (u32)q1->csr_size;
	info.dma_addr_bits = 40;
	info.irq_num       = (q1->irq > 0) ? (u32)q1->irq : 0;
	info.active_chunks = (u32)atomic_read(&q1->active_chunks);
	info.active_bytes  = (u64)atomic64_read(&q1->active_bytes);

	spin_lock_irqsave(&q1->irq_lock, flags);
	info.irq_count = q1->irq_count;
	spin_unlock_irqrestore(&q1->irq_lock, flags);

	if (copy_to_user(arg, &info, sizeof(info)))
		return -EFAULT;
	return 0;
}

static long q1_ioctl_mem_alloc(struct q1_file_ctx *fctx, void __user *arg)
{
	struct q1_dev *q1 = fctx->q1;
	struct q1_mem_alloc req;
	struct q1_buf *buf;
	size_t aligned_size;
	int handle, ret;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;

	if (req.size == 0 || req.size > (2ULL << 30))
		return -EINVAL;
	if ((req.flags & Q1_MEM_F_HIGH_ONLY) && (req.flags & Q1_MEM_F_LOW_ONLY))
		return -EINVAL;

	aligned_size = PAGE_ALIGN(req.size);
	if (aligned_size < req.size)
		return -EINVAL;

	buf = kzalloc(sizeof(*buf), GFP_KERNEL);
	if (!buf)
		return -ENOMEM;

	kref_init(&buf->ref);
	buf->q1    = q1;
	buf->size  = aligned_size;
	buf->flags = req.flags;

	if (req.flags & Q1_MEM_F_LOW_ONLY) {
		ret = q1_try_alloc_on_dev(q1->low_dev, buf, aligned_size, req.flags);
	} else if (req.flags & Q1_MEM_F_HIGH_ONLY) {
		ret = q1_try_alloc_on_dev(q1->dev, buf, aligned_size, req.flags);
	} else if (req.flags & Q1_MEM_F_PREFER_LOW) {
		ret = q1_try_alloc_on_dev(q1->low_dev, buf, aligned_size, req.flags);
		if (ret)
			ret = q1_try_alloc_on_dev(q1->dev, buf, aligned_size, req.flags);
	} else {
		/* Default: high device CMA first, then low default CMA / buddy */
		ret = q1_try_alloc_on_dev(q1->dev, buf, aligned_size, req.flags);
		if (ret)
			ret = q1_try_alloc_on_dev(q1->low_dev, buf, aligned_size, req.flags);
	}

	if (ret) {
		kfree(buf);
		return ret;
	}

	atomic_inc(&q1->active_chunks);
	atomic64_add(aligned_size, &q1->active_bytes);

	mutex_lock(&fctx->buf_lock);
	handle = idr_alloc(&fctx->bufs, buf, 1, Q1_MAX_HANDLES, GFP_KERNEL);
	mutex_unlock(&fctx->buf_lock);

	if (handle < 0) {
		kref_put(&buf->ref, q1_buf_release);
		return handle;
	}

	req.size        = aligned_size;
	req.handle      = (u32)handle;
	req.phys_addr   = (u64)buf->dma_addr;
	req.mmap_offset = (u64)handle << PAGE_SHIFT;
	req.pool        = buf->pool;
	req.reserved    = 0;

	if (copy_to_user(arg, &req, sizeof(req))) {
		mutex_lock(&fctx->buf_lock);
		idr_remove(&fctx->bufs, handle);
		mutex_unlock(&fctx->buf_lock);
		kref_put(&buf->ref, q1_buf_release);
		return -EFAULT;
	}

	return 0;
}

static long q1_ioctl_mem_free(struct q1_file_ctx *fctx, void __user *arg)
{
	struct q1_mem_free req;
	struct q1_buf *buf;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;
	if (req.handle == 0)
		return -EINVAL;

	mutex_lock(&fctx->buf_lock);
	buf = idr_remove(&fctx->bufs, req.handle);
	mutex_unlock(&fctx->buf_lock);

	if (!buf)
		return -ENOENT;

	kref_put(&buf->ref, q1_buf_release);
	return 0;
}

static long q1_ioctl_mem_sync(struct q1_file_ctx *fctx, void __user *arg)
{
	struct q1_mem_sync req;
	struct q1_buf *buf;
	size_t sync_len;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;
	if (req.handle == 0)
		return -EINVAL;
	if (req.dir != Q1_SYNC_TO_DEVICE && req.dir != Q1_SYNC_FROM_DEVICE)
		return -EINVAL;

	mutex_lock(&fctx->buf_lock);
	buf = idr_find(&fctx->bufs, req.handle);
	if (buf)
		kref_get(&buf->ref);
	mutex_unlock(&fctx->buf_lock);

	if (!buf)
		return -ENOENT;

	if (req.offset > buf->size) {
		kref_put(&buf->ref, q1_buf_release);
		return -EINVAL;
	}

	sync_len = (req.size == 0) ? (buf->size - req.offset) : req.size;
	if (sync_len > buf->size - req.offset) {
		kref_put(&buf->ref, q1_buf_release);
		return -EINVAL;
	}

	if (sync_len > 0 && !(buf->flags & Q1_MEM_F_WC)) {
		if (req.dir == Q1_SYNC_TO_DEVICE) {
			dma_sync_single_for_device(buf->alloc_dev,
						   buf->dma_addr + req.offset,
						   sync_len, DMA_TO_DEVICE);
		} else {
			dma_sync_single_for_cpu(buf->alloc_dev,
						buf->dma_addr + req.offset,
						sync_len, DMA_FROM_DEVICE);
		}
	} else if (buf->flags & Q1_MEM_F_WC) {
		/* Flush write-combine store buffers */
		mb();
	}

	kref_put(&buf->ref, q1_buf_release);
	return 0;
}

static long q1_ioctl_submit(struct q1_dev *q1, void __user *arg)
{
	struct q1_submit req;
	u32 timeout_ms, status, err_code;
	bool use_irq;
	long ret = 0;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;

	timeout_ms = req.timeout_ms ? req.timeout_ms : Q1_DEFAULT_TIMEOUT_MS;
	use_irq = (q1->irq > 0) && !(req.flags & Q1_SUBMIT_F_POLL);

	if (mutex_lock_interruptible(&q1->hw_lock))
		return -ERESTARTSYS;

	status = q1_csr_read(q1, Q1_REG_CTRL_STATUS);
	if (status & Q1_CTRL_BUSY) {
		mutex_unlock(&q1->hw_lock);
		return -EBUSY;
	}

	/* Clear stale latched flags */
	if (status & (Q1_CTRL_DONE | Q1_CTRL_ERROR))
		q1_csr_write(q1, Q1_REG_CTRL_STATUS,
			     Q1_CTRL_DONE | Q1_CTRL_ERROR);

	reinit_completion(&q1->irq_done);

	/* Program registers */
	q1_csr_write(q1, Q1_REG_DATA_BASE_LO, (u32)(req.data_base & 0xFFFFFFFFULL));
	q1_csr_write(q1, Q1_REG_DATA_BASE_HI, (u32)(req.data_base >> 32));
	q1_csr_write(q1, Q1_REG_CMD_LO, req.insn_addr);
	q1_csr_write(q1, Q1_REG_CMD_HI, req.insn_count);

	/* Launch (with IRQ_EN if using interrupts) */
	q1_csr_write(q1, Q1_REG_CTRL_STATUS,
		     Q1_CTRL_LAUNCH | (use_irq ? Q1_CTRL_IRQ_EN : 0u));

	if (use_irq) {
		long wret = wait_for_completion_interruptible_timeout(
				&q1->irq_done, msecs_to_jiffies(timeout_ms));
		if (wret == 0) {
			q1_hw_reset_locked(q1, Q1_RESET_TIMEOUT_MS, &status);
			req.status_reg = status;
			req.err_code   = q1_csr_read(q1, Q1_REG_ERR_CODE);
			ret = -ETIMEDOUT;
			goto out_unlock;
		} else if (wret < 0) {
			q1_hw_reset_locked(q1, Q1_RESET_TIMEOUT_MS, &status);
			ret = wret;
			goto out_unlock;
		} else {
			unsigned long flags;

			spin_lock_irqsave(&q1->irq_lock, flags);
			status   = q1->irq_status;
			err_code = q1->irq_err_code;
			spin_unlock_irqrestore(&q1->irq_lock, flags);
		}
	} else {
		unsigned long deadline = jiffies + msecs_to_jiffies(timeout_ms);

		for (;;) {
			status = q1_csr_read(q1, Q1_REG_CTRL_STATUS);
			if (status & (Q1_CTRL_DONE | Q1_CTRL_ERROR))
				break;
			if (time_after(jiffies, deadline)) {
				q1_hw_reset_locked(q1, Q1_RESET_TIMEOUT_MS, &status);
				req.status_reg = status;
				req.err_code   = q1_csr_read(q1, Q1_REG_ERR_CODE);
				ret = -ETIMEDOUT;
				goto out_unlock;
			}
			if (signal_pending(current)) {
				q1_hw_reset_locked(q1, Q1_RESET_TIMEOUT_MS, &status);
				ret = -ERESTARTSYS;
				goto out_unlock;
			}
			usleep_range(10, 50);
		}
		err_code = q1_csr_read(q1, Q1_REG_ERR_CODE);
		q1_csr_write(q1, Q1_REG_CTRL_STATUS,
			     status & (Q1_CTRL_DONE | Q1_CTRL_ERROR));
	}

	req.status_reg   = status;
	req.err_code     = err_code;
	req.cycles       = q1_csr_read(q1, Q1_REG_CYCLE_CNT);
	req.insn_retired = q1_csr_read(q1, Q1_REG_INSN_RET_CNT);

out_unlock:
	mutex_unlock(&q1->hw_lock);

	if (copy_to_user(arg, &req, sizeof(req)))
		return -EFAULT;
	return ret;
}

static long q1_ioctl_reset(struct q1_dev *q1, void __user *arg)
{
	struct q1_reset req;
	int ret;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;

	if (mutex_lock_interruptible(&q1->hw_lock))
		return -ERESTARTSYS;

	ret = q1_hw_reset_locked(q1, req.timeout_ms, &req.status_reg);
	mutex_unlock(&q1->hw_lock);

	if (copy_to_user(arg, &req, sizeof(req)))
		return -EFAULT;
	return ret;
}

static long q1_ioctl_mmio(struct q1_dev *q1, void __user *arg, bool is_write)
{
	struct q1_mmio req;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;

	if ((req.offset & 0x3u) || req.offset >= q1->csr_size)
		return -EINVAL;

	if (is_write) {
		q1_csr_write(q1, req.offset, req.value);
		return 0;
	}

	req.value = q1_csr_read(q1, req.offset);
	if (copy_to_user(arg, &req, sizeof(req)))
		return -EFAULT;
	return 0;
}

static long q1_ioctl_wait_irq(struct q1_dev *q1, void __user *arg)
{
	struct q1_wait_irq req;
	u32 timeout_ms;
	unsigned long flags;
	long wret;

	if (q1->irq <= 0)
		return -ENODEV;
	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;

	timeout_ms = req.timeout_ms ? req.timeout_ms : Q1_DEFAULT_TIMEOUT_MS;
	wret = wait_for_completion_interruptible_timeout(
			&q1->irq_done, msecs_to_jiffies(timeout_ms));
	if (wret == 0)
		return -ETIMEDOUT;
	if (wret < 0)
		return wret;

	spin_lock_irqsave(&q1->irq_lock, flags);
	req.status_reg = q1->irq_status;
	req.err_code   = q1->irq_err_code;
	req.irq_count  = q1->irq_count;
	req.reserved   = 0;
	spin_unlock_irqrestore(&q1->irq_lock, flags);

	if (copy_to_user(arg, &req, sizeof(req)))
		return -EFAULT;
	return 0;
}

static long q1_ioctl_claim(struct file *file, struct q1_dev *q1,
			   void __user *arg, bool is_yield)
{
	struct q1_claim req;
	long ret = 0;

	if (copy_from_user(&req, arg, sizeof(req)))
		return -EFAULT;
	if (req.owner_token == 0)
		return -EINVAL;

	mutex_lock(&q1->owner_lock);
	if (is_yield) {
		if (q1->active_owner_file == file &&
		    q1->active_owner_token == req.owner_token) {
			q1->active_owner_file  = NULL;
			q1->active_owner_token = 0;
		}
	} else {
		if (q1->active_owner_file &&
		    (q1->active_owner_file != file ||
		     q1->active_owner_token != req.owner_token)) {
			ret = -EBUSY;
		} else {
			bool same = (q1->last_owner_file == file &&
				     q1->last_owner_token == req.owner_token);
			req.switched           = same ? 0u : 1u;
			req.reserved           = 0;
			q1->active_owner_file  = file;
			q1->active_owner_token = req.owner_token;
			q1->last_owner_file    = file;
			q1->last_owner_token   = req.owner_token;
		}
	}
	mutex_unlock(&q1->owner_lock);

	if (ret)
		return ret;
	if (!is_yield && copy_to_user(arg, &req, sizeof(req)))
		return -EFAULT;
	return 0;
}

/* ------------------------------------------------------------------------- */
/* File operations                                                           */
/* ------------------------------------------------------------------------- */

static int q1_open(struct inode *inode, struct file *file)
{
	struct miscdevice *mdev = file->private_data;
	struct q1_dev *q1 = container_of(mdev, struct q1_dev, miscdev);
	struct q1_file_ctx *fctx;

	fctx = kzalloc(sizeof(*fctx), GFP_KERNEL);
	if (!fctx)
		return -ENOMEM;

	fctx->q1 = q1;
	mutex_init(&fctx->buf_lock);
	idr_init(&fctx->bufs);
	file->private_data = fctx;
	return 0;
}

static int q1_release(struct inode *inode, struct file *file)
{
	struct q1_file_ctx *fctx = file->private_data;
	struct q1_dev *q1 = fctx->q1;
	struct q1_buf *buf;
	int id;

	/* Release active claim if held by this fd */
	mutex_lock(&q1->owner_lock);
	if (q1->active_owner_file == file) {
		q1->active_owner_file  = NULL;
		q1->active_owner_token = 0;
	}
	if (q1->last_owner_file == file) {
		q1->last_owner_file  = NULL;
		q1->last_owner_token = 0;
	}
	mutex_unlock(&q1->owner_lock);

	/* Release all DMA buffers owned by this fd */
	mutex_lock(&fctx->buf_lock);
	idr_for_each_entry(&fctx->bufs, buf, id) {
		idr_remove(&fctx->bufs, id);
		kref_put(&buf->ref, q1_buf_release);
	}
	idr_destroy(&fctx->bufs);
	mutex_unlock(&fctx->buf_lock);

	kfree(fctx);
	return 0;
}

static ssize_t q1_read(struct file *file, char __user *ubuf,
		       size_t count, loff_t *ppos)
{
	struct q1_file_ctx *fctx = file->private_data;
	struct q1_dev *q1 = fctx->q1;
	char kbuf[384];
	u32 core_id, status, err_code, cycles;
	u64 irq_cnt;
	unsigned long flags;
	int len;

	core_id  = q1_csr_read(q1, Q1_REG_CORE_ID);
	status   = q1_csr_read(q1, Q1_REG_CTRL_STATUS);
	err_code = q1_csr_read(q1, Q1_REG_ERR_CODE);
	cycles   = q1_csr_read(q1, Q1_REG_CYCLE_CNT);

	spin_lock_irqsave(&q1->irq_lock, flags);
	irq_cnt = q1->irq_count;
	spin_unlock_irqrestore(&q1->irq_lock, flags);

	len = scnprintf(kbuf, sizeof(kbuf),
			"driver:        %s (ABI v%u)\n"
			"csr_phys:      %pa (size %zu)\n"
			"core_id:       0x%08x (%c%c%c%c)\n"
			"ctrl_status:   0x%08x (busy=%u done=%u err=%u irq_en=%u)\n"
			"err_code:      0x%08x\n"
			"cycles:        %u\n"
			"irq:           %d (count=%llu)\n"
			"dma_active:    %d chunks, %lld bytes (%lld MiB)\n",
			Q1_DRV_NAME, Q1_NPU_ABI_VERSION,
			&q1->csr_phys, (size_t)q1->csr_size,
			core_id,
			(core_id >> 24) & 0xff ? (char)((core_id >> 24) & 0xff) : '.',
			(core_id >> 16) & 0xff ? (char)((core_id >> 16) & 0xff) : '.',
			(core_id >> 8)  & 0xff ? (char)((core_id >> 8)  & 0xff) : '.',
			(core_id)       & 0xff ? (char)((core_id)       & 0xff) : '.',
			status,
			!!(status & Q1_CTRL_BUSY),
			!!(status & Q1_CTRL_DONE),
			!!(status & Q1_CTRL_ERROR),
			!!(status & Q1_CTRL_IRQ_EN),
			err_code, cycles,
			q1->irq, irq_cnt,
			atomic_read(&q1->active_chunks),
			(long long)atomic64_read(&q1->active_bytes),
			(long long)(atomic64_read(&q1->active_bytes) >> 20));

	return simple_read_from_buffer(ubuf, count, ppos, kbuf, len);
}

static int q1_mmap(struct file *file, struct vm_area_struct *vma)
{
	struct q1_file_ctx *fctx = file->private_data;
	struct q1_dev *q1 = fctx->q1;
	size_t map_size = vma->vm_end - vma->vm_start;
	u32 handle = (u32)vma->vm_pgoff;
	struct q1_buf *buf;
	int ret;

	/* Offset 0 -> CSR MMIO aperture (64 KiB, Device-nGnRE) */
	if (handle == 0) {
		if (map_size == 0 || map_size > q1->csr_size)
			return -EINVAL;
		vma->vm_page_prot = pgprot_device(vma->vm_page_prot);
		return io_remap_pfn_range(vma, vma->vm_start,
					  q1->csr_phys >> PAGE_SHIFT,
					  map_size, vma->vm_page_prot);
	}

	/* Handle >= 1 -> DMA buffer allocated via Q1_IOC_MEM_ALLOC */
	mutex_lock(&fctx->buf_lock);
	buf = idr_find(&fctx->bufs, handle);
	if (buf)
		kref_get(&buf->ref);
	mutex_unlock(&fctx->buf_lock);

	if (!buf)
		return -ENOENT;

	if (map_size == 0 || map_size > buf->size) {
		kref_put(&buf->ref, q1_buf_release);
		return -EINVAL;
	}

	if (buf->wc_vaddr) {
		vma->vm_pgoff = 0;
		ret = dma_mmap_coherent(buf->alloc_dev, vma,
					buf->wc_vaddr, buf->dma_addr, map_size);
	} else {
		/* Default: Normal Write-Back Cacheable mapping */
		ret = remap_pfn_range(vma, vma->vm_start,
				      page_to_pfn(buf->pages),
				      map_size, vma->vm_page_prot);
	}

	if (ret) {
		kref_put(&buf->ref, q1_buf_release);
		return ret;
	}

	vma->vm_private_data = buf;
	vma->vm_ops = &q1_vm_ops;
	return 0;
}

static long q1_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
	struct q1_file_ctx *fctx = file->private_data;
	struct q1_dev *q1 = fctx->q1;
	void __user *uarg = (void __user *)arg;

	switch (cmd) {
	case Q1_IOC_GET_INFO:
		return q1_ioctl_get_info(q1, uarg);
	case Q1_IOC_MEM_ALLOC:
		return q1_ioctl_mem_alloc(fctx, uarg);
	case Q1_IOC_MEM_FREE:
		return q1_ioctl_mem_free(fctx, uarg);
	case Q1_IOC_MEM_SYNC:
		return q1_ioctl_mem_sync(fctx, uarg);
	case Q1_IOC_SUBMIT:
		return q1_ioctl_submit(q1, uarg);
	case Q1_IOC_RESET:
		return q1_ioctl_reset(q1, uarg);
	case Q1_IOC_MMIO_READ:
		return q1_ioctl_mmio(q1, uarg, false);
	case Q1_IOC_MMIO_WRITE:
		return q1_ioctl_mmio(q1, uarg, true);
	case Q1_IOC_WAIT_IRQ:
		return q1_ioctl_wait_irq(q1, uarg);
	case Q1_IOC_CLAIM:
		return q1_ioctl_claim(file, q1, uarg, false);
	case Q1_IOC_YIELD:
		return q1_ioctl_claim(file, q1, uarg, true);
	default:
		return -ENOTTY;
	}
}

static const struct file_operations q1_fops = {
	.owner          = THIS_MODULE,
	.open           = q1_open,
	.release        = q1_release,
	.read           = q1_read,
	.mmap           = q1_mmap,
	.unlocked_ioctl = q1_ioctl,
	.compat_ioctl   = compat_ptr_ioctl,
};

/* ------------------------------------------------------------------------- */
/* Platform driver probe / remove                                            */
/* ------------------------------------------------------------------------- */

static int q1_probe(struct platform_device *pdev)
{
	struct device *dev = &pdev->dev;
	struct q1_dev *q1;
	struct resource *res;
	int ret;

	q1 = devm_kzalloc(dev, sizeof(*q1), GFP_KERNEL);
	if (!q1)
		return -ENOMEM;

	q1->dev = dev;
	spin_lock_init(&q1->irq_lock);
	mutex_init(&q1->hw_lock);
	mutex_init(&q1->owner_lock);
	init_completion(&q1->irq_done);
	atomic_set(&q1->active_chunks, 0);
	atomic64_set(&q1->active_bytes, 0);

	res = platform_get_resource(pdev, IORESOURCE_MEM, 0);
	if (!res)
		return -EINVAL;

	q1->csr_phys = res->start;
	q1->csr_size = resource_size(res);
	q1->csr = devm_ioremap_resource(dev, res);
	if (IS_ERR(q1->csr))
		return PTR_ERR(q1->csr);

	/* Bind device-specific high CMA pool (q1_cma_high in DT) if present */
	ret = of_reserved_mem_device_init(dev);
	if (ret && ret != -ENODEV)
		dev_warn(dev, "reserved-memory init returned %d, continuing\n", ret);

	ret = dma_set_mask_and_coherent(dev, DMA_BIT_MASK(40));
	if (ret) {
		dev_err(dev, "failed to set 40-bit DMA mask: %d\n", ret);
		goto err_rmem;
	}

	q1->irq = platform_get_irq_optional(pdev, 0);
	if (q1->irq > 0) {
		ret = devm_request_irq(dev, q1->irq, q1_irq_handler,
				       0, Q1_DRV_NAME, q1);
		if (ret) {
			dev_err(dev, "failed to request IRQ %d: %d\n", q1->irq, ret);
			goto err_rmem;
		}
	} else {
		q1->irq = 0;
		dev_warn(dev, "no IRQ configured; polling fallback active\n");
	}

	q1->miscdev.minor = MISC_DYNAMIC_MINOR;
	q1->miscdev.name  = Q1_DRV_NAME;
	q1->miscdev.fops  = &q1_fops;
	q1->miscdev.mode  = 0660;

	ret = misc_register(&q1->miscdev);
	if (ret) {
		dev_err(dev, "misc_register failed: %d\n", ret);
		goto err_rmem;
	}

	/*
	 * miscdev.this_device has cma_area == NULL, so DMA allocations on it
	 * target the global default linux,cma (DDR_LOW) and 32-bit buddy pool.
	 */
	q1->low_dev = q1->miscdev.this_device;
	ret = dma_coerce_mask_and_coherent(q1->low_dev, DMA_BIT_MASK(32));
	if (ret) {
		dev_warn(dev, "low_dev 32-bit DMA mask failed (%d), using main dev\n", ret);
		q1->low_dev = q1->dev;
	}

	platform_set_drvdata(pdev, q1);

	/*
	 * Note: Intentionally avoid reading CSR during probe so the module can
	 * be loaded cleanly even before a PL bitstream is programmed.
	 */
	dev_info(dev, "probed /dev/%s (csr=%pa size=%zu irq=%d)\n",
		 Q1_DRV_NAME, &q1->csr_phys, (size_t)q1->csr_size, q1->irq);
	return 0;

err_rmem:
	of_reserved_mem_device_release(dev);
	return ret;
}

static void q1_remove(struct platform_device *pdev)
{
	struct q1_dev *q1 = platform_get_drvdata(pdev);

	misc_deregister(&q1->miscdev);
	of_reserved_mem_device_release(&pdev->dev);
	dev_info(&pdev->dev, "removed /dev/%s\n", Q1_DRV_NAME);
}

static const struct of_device_id q1_of_match[] = {
	{ .compatible = "q1,npu-v4" },
	{ .compatible = "q1,npu-v3" },
	{ .compatible = "q1,npu" },
	{ /* sentinel */ }
};
MODULE_DEVICE_TABLE(of, q1_of_match);

static struct platform_driver q1_platform_driver = {
	.probe  = q1_probe,
	.remove = q1_remove,
	.driver = {
		.name           = Q1_DRV_NAME,
		.of_match_table = q1_of_match,
	},
};

module_platform_driver(q1_platform_driver);

MODULE_LICENSE("GPL");
MODULE_AUTHOR("Q1-NPU Project");
MODULE_DESCRIPTION("Q1-NPU PL Accelerator Driver (Dual-Pool DMA + IRQ + Hybrid CSR)");
MODULE_VERSION("1.0");
