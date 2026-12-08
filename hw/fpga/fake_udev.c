/*
 * Minimal libudev.so.1 shim for headless Linux containers where Vivado's
 * WebTalk / libudev device enumeration crashes during implementation.
 */
typedef struct fake_udev { int dummy; } fake_udev;
typedef struct fake_enumerate { int dummy; } fake_enumerate;

static fake_udev fake_udev_obj;
static fake_enumerate fake_enumerate_obj;

void *udev_new(void) { return &fake_udev_obj; }
void udev_unref(void *udev) { (void)udev; }

void *udev_enumerate_new(void *udev) { (void)udev; return &fake_enumerate_obj; }
int  udev_enumerate_scan_devices(void *enumerate) { (void)enumerate; return 0; }
void *udev_enumerate_get_list_entry(void *enumerate) { (void)enumerate; return 0; }
void udev_enumerate_unref(void *enumerate) { (void)enumerate; }

void *udev_list_entry_get_next(void *entry) { (void)entry; return 0; }
const char *udev_list_entry_get_name(void *entry) { (void)entry; return 0; }
const char *udev_list_entry_get_value(void *entry) { (void)entry; return 0; }

void *udev_device_new_from_syspath(void *udev, const char *syspath)
{
    (void)udev;
    (void)syspath;
    return 0;
}
void udev_device_unref(void *device) { (void)device; }
const char *udev_device_get_devnode(void *device) { (void)device; return 0; }
const char *udev_device_get_devpath(void *device) { (void)device; return 0; }
const char *udev_device_get_devtype(void *device) { (void)device; return 0; }
const char *udev_device_get_subsystem(void *device) { (void)device; return 0; }
const char *udev_device_get_sysname(void *device) { (void)device; return 0; }
const char *udev_device_get_sysnum(void *device) { (void)device; return 0; }
const char *udev_device_get_syspath(void *device) { (void)device; return 0; }
void *udev_device_get_properties_list_entry(void *device) { (void)device; return 0; }
void *udev_device_get_devlinks_list_entry(void *device) { (void)device; return 0; }
